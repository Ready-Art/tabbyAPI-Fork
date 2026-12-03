"""
GPU-free tests for Mistral Medium 3.5 support (e.g. Behemoth-128B-v3):
the real chat template (tools + reasoning_effort + [THINK] chunks), the
'mistral' tool-call parser, the none/high effort aliases, and the
mistral+yarn detection predicate.

Template fixture: tests/fixtures/mistral3_5_chat_template.jinja (verbatim
copy of the Behemoth-128B-v3 chat_template.jinja).
"""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from common.templating import PromptTemplate
from endpoints.OAI.types.chat_completion import ChatCompletionMessage, ChatCompletionRequest
from endpoints.OAI.utils.tools import get_toolcall_tags, parse_toolcalls

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "mistral3_5_chat_template.jinja")
with open(FIXTURE, encoding="utf8") as f:
    RAW_TEMPLATE = f.read()

MISTRAL_ALIASES = {"minimal": "none", "low": "none", "medium": "high", "xhigh": "high"}


def _template():
    return PromptTemplate(name="mistral3_5", raw_template=RAW_TEMPLATE)


class Mistral3_5TemplateTests(unittest.IsolatedAsyncioTestCase):
    async def test_effort_high_settings_block(self):
        out = await _template().render({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",
        })
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]', out)
        self.assertIn("[INST]", out)

    async def test_effort_none_settings_block(self):
        out = await _template().render({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
        })
        self.assertIn('[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS]', out)

    async def test_effort_undefined_defaults_none(self):
        out = await _template().render({"messages": [{"role": "user", "content": "hi"}]})
        self.assertIn('"reasoning_effort": "none"', out)

    async def test_invalid_effort_raises(self):
        # The template enforces the two-tier contract; the container's aliases
        # must map every OAI level onto {none, high} before rendering.
        with self.assertRaises(Exception):
            await _template().render({
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "medium",
            })

    async def test_tools_block_before_first_user(self):
        tools = [{"type": "function", "function": {
            "name": "get_weather",
            "description": "Weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }}]
        out = await _template().render({
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": tools,
            "reasoning_effort": "none",
        })
        self.assertIn("[AVAILABLE_TOOLS]", out)
        self.assertIn("[/AVAILABLE_TOOLS]", out)
        self.assertIn("get_weather", out)
        self.assertLess(out.index("[AVAILABLE_TOOLS]"), out.index("[INST]"))

    async def test_assistant_thinking_chunk(self):
        out = await _template().render({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "pondering"},
                    {"type": "text", "text": "hello"},
                ]},
                {"role": "user", "content": "again"},
            ],
            "reasoning_effort": "high",
        })
        self.assertIn("[THINK]pondering[/THINK]", out)
        self.assertIn("hello", out)

    async def test_reasoning_content_field(self):
        out = await _template().render({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello", "reasoning_content": "pondering"},
                {"role": "user", "content": "again"},
            ],
        })
        self.assertIn("[THINK]pondering[/THINK]", out)

    async def test_tool_call_and_result_roundtrip(self):
        out = await _template().render({
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                ]},
                {"role": "tool", "content": "sunny"},
            ],
            "reasoning_effort": "none",
        })
        self.assertIn('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}', out)
        self.assertIn("[TOOL_RESULTS]sunny[/TOOL_RESULTS]", out)


class Mistral3_5ToolCallTests(unittest.TestCase):
    def test_tags(self):
        start, end = get_toolcall_tags("mistral")
        self.assertEqual(start, "[TOOL_CALLS]")
        self.assertIsNone(end)

    def test_simple_call(self):
        calls = parse_toolcalls(
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}', "mistral")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].function.name, "get_weather")
        self.assertEqual(json.loads(calls[0].function.arguments), {"city": "Paris"})

    def test_parallel_calls(self):
        text = ('[TOOL_CALLS]read[ARGS]{"filePath": "/a.jpg"}\n'
                '[TOOL_CALLS]read[ARGS]{"filePath": "/b.jpg"}')
        calls = parse_toolcalls(text, "mistral")
        self.assertEqual(len(calls), 2)
        self.assertEqual([json.loads(c.function.arguments)["filePath"] for c in calls],
                         ["/a.jpg", "/b.jpg"])

    def test_call_after_think_text(self):
        text = '[THINK]I should check the weather.[/THINK]\n[TOOL_CALLS]get_weather[ARGS]{}'
        calls = parse_toolcalls(text, "mistral")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].function.name, "get_weather")
        self.assertEqual(json.loads(calls[0].function.arguments), {})

    def test_no_calls(self):
        self.assertEqual(parse_toolcalls("plain answer", "mistral"), [])

    def test_malformed_args_skipped(self):
        text = '[TOOL_CALLS]bad[ARGS]{not json}\n[TOOL_CALLS]good[ARGS]{"x": 1}'
        calls = parse_toolcalls(text, "mistral")
        self.assertEqual([c.function.name for c in calls], ["good"])


class Mistral3_5DetectionTests(unittest.TestCase):
    def test_detection_predicate(self):
        # Mirrors the container's Mistral Medium 3.5 detection: mistral + yarn.
        # The container reads hf_model.hf_config (transformers AutoConfig), which
        # carries rope_parameters verbatim.
        def is_mistral3_5(cfg):
            rp = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
            yarn = isinstance(rp, dict) and (rp.get("rope_type") or rp.get("type")) == "yarn"
            return (cfg.model_type or "") == "mistral" and yarn

        behemoth = SimpleNamespace(
            model_type="mistral", architectures=["MistralForCausalLM"],
            rope_parameters={"rope_type": "yarn", "type": "yarn", "factor": 64.0},
            rope_scaling=None)
        classic = SimpleNamespace(
            model_type="mistral", architectures=["MistralForCausalLM"],
            rope_parameters=None, rope_scaling=None)
        other = SimpleNamespace(
            model_type="llama", architectures=["LlamaForCausalLM"],
            rope_parameters={"rope_type": "yarn"}, rope_scaling=None)
        self.assertTrue(is_mistral3_5(behemoth))
        self.assertFalse(is_mistral3_5(classic))
        self.assertFalse(is_mistral3_5(other))

    def test_reasoning_tags_match_template(self):
        # The container defaults the reasoning tags to [THINK]/[/THINK] for this
        # family; they must match what the template actually emits.
        self.assertIn("[THINK]", RAW_TEMPLATE)
        self.assertIn("[/THINK]", RAW_TEMPLATE)


class Mistral3_5EffortAliasTests(unittest.IsolatedAsyncioTestCase):
    async def _render(self, request, aliases=None):
        from endpoints.OAI.utils import chat_completion as cc

        captured = {}

        async def fake_format(messages, template_vars):
            captured.update(template_vars)
            return "prompt", None, template_vars

        container = SimpleNamespace(
            force_enable_thinking=False,
            force_thought_block=False,
            reasoning=False,
            reasoning_start_token="",
            reasoning_suppress_header="",
        )
        if aliases is not None:
            container.reasoning_effort_aliases = aliases
        with (
            patch.object(cc.model, "container", container),
            patch.object(cc, "format_messages_with_template", fake_format),
        ):
            await cc.apply_chat_template(request)
        return captured

    async def test_medium_aliases_to_high(self):
        req = ChatCompletionRequest(
            messages=[ChatCompletionMessage(content="hi")], reasoning_effort="medium")
        vars_ = await self._render(req, aliases=MISTRAL_ALIASES)
        self.assertEqual(vars_["reasoning_effort"], "high")
        self.assertIs(vars_["enable_thinking"], True)

    async def test_low_aliases_to_none(self):
        req = ChatCompletionRequest(
            messages=[ChatCompletionMessage(content="hi")], reasoning_effort="low")
        vars_ = await self._render(req, aliases=MISTRAL_ALIASES)
        self.assertEqual(vars_["reasoning_effort"], "none")
        self.assertIs(vars_["enable_thinking"], False)

    async def test_xhigh_aliases_to_high(self):
        req = ChatCompletionRequest(
            messages=[ChatCompletionMessage(content="hi")], reasoning_effort="xhigh")
        vars_ = await self._render(req, aliases=MISTRAL_ALIASES)
        self.assertEqual(vars_["reasoning_effort"], "high")

    async def test_none_disables_thinking(self):
        req = ChatCompletionRequest(
            messages=[ChatCompletionMessage(content="hi")], reasoning_effort="none")
        vars_ = await self._render(req, aliases=MISTRAL_ALIASES)
        self.assertEqual(vars_["reasoning_effort"], "none")
        self.assertIs(vars_["enable_thinking"], False)

    async def test_every_oai_level_lands_in_template_tiers(self):
        for effort in ("none", "minimal", "low", "medium", "high", "xhigh"):
            req = ChatCompletionRequest(
                messages=[ChatCompletionMessage(content="hi")], reasoning_effort=effort)
            vars_ = await self._render(req, aliases=MISTRAL_ALIASES)
            self.assertIn(vars_["reasoning_effort"], ("none", "high"))


if __name__ == "__main__":
    unittest.main()