"""Muse parser: header-less ANSWER after a thought close must not be dropped.

Muse tunes routinely write the reply as bare prose right after <|eom|> with no fresh
"<|start|>assistant to=user<|message|>" header. The parser used to discard that as
"preamble" -> thought visible, reply EMPTY. It must route to content instead.

Genuine preamble (before any channel opens) is still dropped, and tool channels are
unaffected.

CPU-only. Usage: cd tabbyAPI-Fork && PYTHONPATH=. python tests/test_muse_bare_answer.py
"""

import unittest

from endpoints.OAI.utils.toolcall_formats.muse import MuseChannelParser

TH_OPEN = "<|start|>assistant to=self<|message|>"
US_OPEN = "<|start|>assistant to=user<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"


def run(chunks, start_in_reasoning=False, initial_recipient=None):
    p = MuseChannelParser(start_in_reasoning, initial_recipient)
    r, c, t = [], [], []
    for ch in chunks:
        a, b, d = p.feed(ch)
        r.append(a); c.append(b); t.append(d)
    a, b, d = p.flush()
    r.append(a); c.append(b); t.append(d)
    return "".join(r), "".join(c), "".join(t)


class BareAnswerTests(unittest.TestCase):
    def test_bare_answer_after_thought_close(self):
        s = TH_OPEN + "weighing the risks" + EOM + "The thief kneels at the vault." + EOT
        r, c, t = run([s], start_in_reasoning=False)
        self.assertIn("weighing the risks", r)
        self.assertIn("The thief kneels at the vault.", c)   # was DROPPED before the fix
        self.assertEqual(t, "")

    def test_bare_answer_prefilled_reasoning(self):
        # force_thought_block prefills the opener: stream starts with the thought body
        s = "planning the approach" + EOM + "She traces the seams." + EOT
        r, c, _ = run([s], start_in_reasoning=True)
        self.assertIn("planning the approach", r)
        self.assertIn("She traces the seams.", c)

    def test_bare_answer_split_across_chunks(self):
        s = TH_OPEN + "thinking" + EOM + "The vault opens slowly." + EOT
        chunks = [s[i:i + 3] for i in range(0, len(s), 3)]
        r, c, _ = run(chunks)
        self.assertIn("thinking", r)
        self.assertIn("The vault opens slowly.", c)

    def test_explicit_answer_header_still_works(self):
        s = TH_OPEN + "thinking" + EOM + US_OPEN + "Answer text." + EOT
        r, c, _ = run([s])
        self.assertIn("thinking", r)
        self.assertIn("Answer text.", c)

    def test_true_preamble_still_dropped(self):
        # nothing has opened a channel yet -> genuine preamble, not an answer
        r, c, _ = run(["stray preamble text " + TH_OPEN + "thought" + EOM])
        self.assertNotIn("stray preamble", c)
        self.assertNotIn("stray preamble", r)
        self.assertIn("thought", r)

    def test_tool_channel_unaffected(self):
        s = (TH_OPEN + "plan" + EOM + "<|start|>assistant to=write_file<|message|>"
             + '{"path":"a.txt"}' + EOT)
        r, c, t = run([s])
        self.assertIn("plan", r)
        self.assertIn('{"path":"a.txt"}', t)
        self.assertEqual(c, "")

    def test_reasoning_not_leaked_into_content(self):
        # while the thought channel is OPEN its body must stay reasoning
        r, c, _ = run([TH_OPEN + "only thinking so far"])
        self.assertIn("only thinking so far", r)
        self.assertEqual(c, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
