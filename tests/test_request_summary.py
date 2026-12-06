"""CPU-only tests for request summary logging (common/request_summary.py)
and the network.disable_text_completion gate.

No GPU, no torch, no model load. Run:
  venv/bin/python -m unittest tests.test_request_summary -v
"""

import asyncio
import json
import unittest

from loguru import logger
from starlette.requests import Request

from common.request_summary import (
    classify_chat_body,
    classify_request,
    describe_source,
    log_request_summary,
)
from common.tabby_config import config


def make_request(body: dict, path="/v1/chat/completions", headers=None, client=("127.0.0.1", 1234)):
    raw = json.dumps(body).encode()
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "query_string": b"",
        "root_path": "",
        "scheme": "http",
        "server": ("127.0.0.1", 5000),
        "client": client,
        "headers": [
            (k.lower().encode(), v.encode()) for k, v in (headers or {}).items()
        ],
        "state": {"id": "abcdef1234567890"},
    }

    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}

    return Request(scope, receive)


class ClassifyChatBodyTests(unittest.TestCase):
    def test_regular_chat(self):
        self.assertEqual(classify_chat_body({"messages": [{"role": "user", "content": "hi"}]}), "chat")
        self.assertEqual(classify_chat_body({}), "chat")

    def test_tools_variants(self):
        cases = [
            {"tools": [{"type": "function", "function": {"name": "f"}}]},
            {"functions": [{"name": "f"}]},
            {"tool_choice": "auto"},
            {"tool_choice": {"type": "function", "function": {"name": "f"}}},
            {"messages": [{"role": "tool", "content": "result", "tool_call_id": "1"}]},
            {"messages": [{"role": "assistant", "tool_calls": [{"id": "1"}]}]},
        ]
        for body in cases:
            self.assertEqual(classify_chat_body(body), "chat+tools", body)

    def test_tool_choice_none_is_not_tools(self):
        self.assertEqual(classify_chat_body({"tool_choice": "none"}), "chat")

    def test_reasoning_variants(self):
        cases = [
            {"reasoning_effort": "low"},
            {"reasoning_effort": "medium"},
            {"reasoning_effort": "high"},
            {"reasoning_effort": "xhigh"},
            {"chat_template_kwargs": {"enable_thinking": True}},
            {"template_vars": {"enable_thinking": True}},
            {"chat_template_kwargs": {"enable_thinking": "true"}},
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
            {"reasoning_budget_tokens": 512},
        ]
        for body in cases:
            self.assertEqual(classify_chat_body(body), "chat+reasoning", body)

    def test_reasoning_explicitly_off(self):
        cases = [
            {"reasoning_effort": "none"},
            {"reasoning_effort": "minimal"},
            {"chat_template_kwargs": {"enable_thinking": False}},
        ]
        for body in cases:
            self.assertEqual(classify_chat_body(body), "chat", body)

    def test_tools_and_reasoning(self):
        body = {
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "reasoning_effort": "high",
        }
        self.assertEqual(classify_chat_body(body), "chat+tools+reasoning")

    def test_non_dict_body(self):
        self.assertEqual(classify_chat_body(None), "chat")
        self.assertEqual(classify_chat_body([]), "chat")


class SourceAndRouteTests(unittest.TestCase):
    def test_beavernet_source(self):
        req = make_request({}, headers={"x-tabby-source": "beavernet"})
        self.assertEqual(describe_source(req), "BeaverNET")

    def test_beavernet_source_with_request_id(self):
        req = make_request(
            {}, headers={"x-tabby-source": "beavernet", "x-beavernet-request-id": "r42"}
        )
        self.assertEqual(describe_source(req), "BeaverNET(r42)")

    def test_direct_source(self):
        req = make_request({}, client=("192.168.1.50", 9999))
        self.assertEqual(describe_source(req), "direct(192.168.1.50)")

    def test_route_kinds(self):
        self.assertEqual(
            classify_request(make_request({}, path="/v1/completions"), {}), "completion"
        )
        self.assertEqual(
            classify_request(make_request({}, path="/api/v1/generate"), {}), "kobold"
        )
        self.assertEqual(
            classify_request(
                make_request({"tools": [{"type": "function"}]}, path="/v1/chat/completions"),
                {"tools": [{"type": "function"}]},
            ),
            "chat+tools",
        )


class LogRequestSummaryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.lines = []
        self.sink_id = logger.add(lambda msg: self.lines.append(str(msg)), level="INFO")
        self._old_summary = config.logging.log_request_summary

    async def asyncTearDown(self):
        logger.remove(self.sink_id)
        config.logging.log_request_summary = self._old_summary

    async def test_logs_beavernet_tools_reasoning_line(self):
        config.logging.log_request_summary = True
        req = make_request(
            {
                "model": "my-model",
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "f"}}],
                "chat_template_kwargs": {"enable_thinking": True},
            },
            headers={"x-tabby-source": "beavernet", "x-beavernet-request-id": "r7"},
        )
        await log_request_summary(req)
        self.assertEqual(len(self.lines), 1)
        line = self.lines[0]
        self.assertIn("Request abcdef12:", line)
        self.assertIn("BeaverNET(r7)", line)
        self.assertIn("POST /v1/chat/completions", line)
        self.assertIn("model=my-model", line)
        self.assertIn("kind=chat+tools+reasoning", line)
        self.assertIn("stream=yes", line)

    async def test_logs_direct_regular_chat(self):
        config.logging.log_request_summary = True
        req = make_request({"messages": []}, client=("10.0.0.5", 1))
        await log_request_summary(req)
        self.assertEqual(len(self.lines), 1)
        self.assertIn("direct(10.0.0.5)", self.lines[0])
        self.assertIn("kind=chat", self.lines[0])
        self.assertIn("stream=no", self.lines[0])

    async def test_disabled_logs_nothing(self):
        config.logging.log_request_summary = False
        await log_request_summary(make_request({}))
        self.assertEqual(self.lines, [])

    async def test_invalid_json_body_still_logs(self):
        config.logging.log_request_summary = True
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "query_string": b"",
            "root_path": "",
            "scheme": "http",
            "server": ("127.0.0.1", 5000),
            "client": ("127.0.0.1", 1),
            "headers": [],
            "state": {"id": "0"},
        }

        async def receive():
            return {"type": "http.request", "body": b"not json", "more_body": False}

        await log_request_summary(Request(scope, receive))
        self.assertEqual(len(self.lines), 1)
        self.assertIn("kind=chat", self.lines[0])


if __name__ == "__main__":
    unittest.main()
