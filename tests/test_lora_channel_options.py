"""Per-LoRA channel options (Muse): force_answer_channel / force_thought_transition.

Some tunes write the whole reply INSIDE the thought channel and end the turn there,
so the user sees the answer in the Thinking panel and no reply. Neither
reasoning:false nor enable_thinking:false helps -- the MODEL picks the thought
recipient. Two opt-in per-adapter options:

  force_answer_channel   prefill the ANSWER recipient -> generation starts in the
                         answer channel (thinking disabled for that request)
  force_thought_transition N  keep thinking, cap the thought at N tokens so the
                         closer + answer recipient ARE forced (a large budget never
                         fires because generation stops first)

CPU-only: schema defaults + the real apply_chat_template prefill path.
Usage: cd tabbyAPI-Fork && PYTHONPATH=. python tests/test_lora_channel_options.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from endpoints.OAI.types.chat_completion import ChatCompletionMessage, ChatCompletionRequest

ANSWER = " to=user<|message|>"
THOUGHT = " to=self<|message|>"
GEN = "<|start|>system<|message|>sys<|eot|><|start|>user<|message|>hi<|eot|><|start|>assistant"


def _muse(answer=False, reasoning=True):
    return SimpleNamespace(
        is_muse=True,
        force_thought_block=False,
        force_enable_thinking=False,
        reasoning=reasoning,
        reasoning_start_token=THOUGHT,
        reasoning_end_token="<|eom|>",
        reasoning_suppress_header="",
        reasoning_effort_aliases={},
        answer_channel_token=ANSWER,
        lora_force_answer_channel=answer,
        continuation_closers=[],
    )


class SchemaTests(unittest.TestCase):
    def test_defaults_off(self):
        from common.config_models import LoraInstanceModel
        m = LoraInstanceModel(name="x")
        self.assertFalse(m.force_answer_channel)
        self.assertEqual(m.force_thought_transition, 0)
        self.assertEqual(m.scaling, 1.0)

    def test_accepts_values(self):
        from common.config_models import LoraInstanceModel
        m = LoraInstanceModel(name="x", force_answer_channel=True, force_thought_transition=192)
        self.assertTrue(m.force_answer_channel)
        self.assertEqual(m.force_thought_transition, 192)

    def test_negative_transition_rejected(self):
        from common.config_models import LoraInstanceModel
        with self.assertRaises(Exception):
            LoraInstanceModel(name="x", force_thought_transition=-1)

    def test_answer_token_not_gated_on_reasoning(self):
        """Regression: answer_channel_token was first placed INSIDE the reasoning-gated
        tag-override block, so with reasoning:false it was never set and
        force_answer_channel was silently a no-op. It is a protocol constant."""
        import ast
        import pathlib
        src = pathlib.Path(__file__).resolve().parents[1] / "backends/exllamav2/model.py"
        tree = ast.parse(src.read_text())
        parents = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        assigns = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == "answer_channel_token"
                    for t in n.targets)
        ]
        self.assertTrue(assigns, "answer_channel_token assignment not found")
        for a in assigns:
            node = a
            while node in parents:
                node = parents[node]
                if isinstance(node, ast.If):
                    self.assertNotIn(
                        "reasoning", ast.dump(node.test),
                        "answer_channel_token must not be gated on reasoning",
                    )

    def test_flag_reduction(self):
        # mirrors load_loras: any() for answer-channel, max() for the transition cap
        loras = [{"name": "a"}, {"name": "b", "force_answer_channel": True}]
        self.assertTrue(any(l.get("force_answer_channel", False) for l in loras))
        tt = [{"name": "a", "force_thought_transition": 128}, {"name": "b", "force_thought_transition": 256}]
        self.assertEqual(max(int(l.get("force_thought_transition", 0) or 0) for l in tt), 256)


class PrefillTests(unittest.IsolatedAsyncioTestCase):
    async def _render(self, container, template_vars=None):
        from endpoints.OAI.utils import chat_completion as cc

        async def fake_format(messages, tv):
            return GEN, None, dict(tv)

        req = ChatCompletionRequest(
            messages=[ChatCompletionMessage(content="hi")], add_generation_prompt=True
        )
        if template_vars:
            req.template_vars.update(template_vars)
        with (
            patch.object(cc.model, "container", container),
            patch.object(cc, "format_messages_with_template", fake_format),
        ):
            out, _ = await cc.apply_chat_template(req)
        return out

    async def test_default_still_opens_thought(self):
        out = await self._render(_muse())
        self.assertTrue(out.endswith(THOUGHT), out[-40:])
        self.assertFalse(out.endswith(ANSWER))

    async def test_answer_channel_prefilled(self):
        out = await self._render(_muse(answer=True))
        self.assertTrue(out.endswith(ANSWER), out[-40:])
        self.assertNotIn(THOUGHT, out)

    async def test_answer_channel_idempotent(self):
        # already-open answer channel must not be doubled
        from endpoints.OAI.utils import chat_completion as cc
        async def fake_format(messages, tv):
            return GEN + ANSWER, None, dict(tv)
        req = ChatCompletionRequest(
            messages=[ChatCompletionMessage(content="hi")], add_generation_prompt=True
        )
        with (
            patch.object(cc.model, "container", _muse(answer=True)),
            patch.object(cc, "format_messages_with_template", fake_format),
        ):
            out, _ = await cc.apply_chat_template(req)
        self.assertEqual(out.count(ANSWER), 1)

    async def test_answer_channel_wins_over_thinking_off(self):
        # the option is independent of enable_thinking / reasoning
        out = await self._render(_muse(answer=True, reasoning=False), {"enable_thinking": False})
        self.assertTrue(out.endswith(ANSWER), out[-40:])


if __name__ == "__main__":
    unittest.main(verbosity=2)
