"""CPU-only tests for the thought-phase grammar gate (2026-12-09 degeneration fix).

Run: ../venv/bin/python tests/test_thought_grammar_gate.py
No GPU / model needed.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from backends.exllamav2.grammar import (
    ThoughtGateSpec,
    ThoughtPhaseFilter,
    make_thought_gate,
    LeadingCharacterFilter,
)

PASS = 0
FAIL = 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}")


class FakeInner:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.fed = []
        self.begun = []
        self.completed = False
        self._formatter = "ENGINE"

    def begin(self, p):
        self.begun.append(p)

    def reset(self):
        self.fed = []
        self.begun = []

    def feed(self, t):
        self.fed.append(int(t))

    def clone(self):
        c = FakeInner()
        c.fed = list(self.fed)
        c.begun = list(self.begun)
        c.completed = self.completed
        return c

    def is_completed(self):
        return self.completed

    def next(self):
        return ([1, 2], [])

    def next_set(self):
        return ({1, 2}, set())

    def use_background_worker(self):
        return True

    def can_mask_logits(self):
        return True

    def prepare_logit_mask(self):
        return True

    def mask_logits(self, logits):
        return logits - 1


class FakeTok:
    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, text, encode_special_tokens=False):
        # (1, L) batch shape, like the real ExLlamaV2Tokenizer.encode
        return torch.tensor([self.mapping[text]], dtype=torch.long)


OP, CL = 100, 200          # single-token channel tags (Gemma-4 style)
S1, S2, E1, E2 = 10, 11, 20, 21   # multi-token tags (Mistral style)


def wrap(initial, start=(OP,), end=(CL,)):
    inner = FakeInner()
    f = ThoughtPhaseFilter(inner, ThoughtGateSpec(start, end, initial))
    f.begin("")
    return f, inner


def test_armed_think_then_answer():
    print("armed: opener -> thought (inert) -> closer -> answer constrained")
    f, inner = wrap("armed")
    logits = torch.zeros(4)
    f.feed(OP)                                   # opener
    check("opener not fed", inner.fed == [])
    for t in (5, 6, 7):                          # thought tokens
        f.feed(t)
    check("thought not fed", inner.fed == [])
    check("inert next", f.next() == (None, None))
    check("inert mask", f.mask_logits(logits) is logits)
    check("inert prepare", f.prepare_logit_mask() is True)
    check("inert _formatter", f._formatter is None)
    check("not completed", f.is_completed() is False)
    f.feed(CL)                                   # closer
    check("closer not fed", inner.fed == [])
    check("active _formatter", f._formatter == "ENGINE")
    f.feed(42)                                   # first answer token
    check("answer fed", inner.fed == [42])
    check("active next", f.next() == ([1, 2], []))
    check("active mask", torch.equal(f.mask_logits(logits), logits - 1))


def test_armed_skip_thinking():
    print("armed: model skips thinking -> active on first non-tag token")
    f, inner = wrap("armed")
    f.feed(42)
    check("fed immediately", inner.fed == [42])
    f.feed(43)
    check("second fed", inner.fed == [42, 43])


def test_armed_stray_closer():
    print("armed: stray closer first -> active, closer not fed")
    f, inner = wrap("armed")
    f.feed(CL)
    check("closer dropped", inner.fed == [])
    f.feed(42)
    check("answer fed", inner.fed == [42])


def test_initial_thought():
    print("initial thought (prefilled opener): inert until closer")
    f, inner = wrap("thought")
    f.feed(5)
    f.feed(6)
    check("thought inert", inner.fed == [])
    f.feed(CL)
    f.feed(42)
    check("answer fed", inner.fed == [42])


def test_initial_active():
    print("initial active (thinking-off prefill): transparent")
    f, inner = wrap("active")
    f.feed(42)
    f.feed(OP)          # even a stray opener is just fed (answer phase)
    check("all fed", inner.fed == [42, OP])


def test_clone_independence():
    print("clone: speculative feeds do not touch the original")
    f, inner = wrap("armed")
    f.feed(OP)
    c = f.clone()
    c.feed(5)
    c.feed(CL)
    c.feed(42)
    check("clone active", c.state == "active")
    check("original still thought", f.state == "thought")
    check("original inner untouched", inner.fed == [])
    f.feed(CL)
    f.feed(42)
    check("original resumes", inner.fed == [42])


def test_reset_refeed_resync():
    print("reset + history re-feed replays transitions (external-trim resync)")
    f, inner = wrap("armed")
    hist = [OP, 5, 6, CL, 42, 43]
    for t in hist:
        f.feed(t)
    check("first pass", inner.fed == [42, 43])
    f.reset()
    check("reset state", f.state == "armed")
    for t in hist:
        f.feed(t)
    check("replay feeds answer only", inner.fed == [42, 43])


def test_multitoken_tags():
    print("multi-token tags: prefix buffering + mismatch activation")
    f, inner = wrap("armed", start=(S1, S2), end=(E1, E2))
    f.feed(S1)                                   # partial opener prefix
    check("prefix buffered", inner.fed == [] and f.state == "armed")
    f.feed(S2)                                   # completes opener
    check("thought entered", f.state == "thought")
    f.feed(5)
    f.feed(E1)                                   # partial closer
    check("closer prefix inert", inner.fed == [] and f.state == "thought")
    f.feed(E2)                                   # completes closer
    check("active after closer", f.state == "active")
    f.feed(42)
    check("answer fed", inner.fed == [42])
    # mismatch after partial prefix -> activate and feed everything buffered
    f2, inner2 = wrap("armed", start=(S1, S2), end=(E1, E2))
    f2.feed(S1)
    f2.feed(99)                                  # not S2 -> not a tag
    check("mismatch fed all", inner2.fed == [S1, 99])
    check("mismatch active", f2.state == "active")


def test_closer_spans_trim_window():
    print("thought: closer spanning the sliding window (multi-token)")
    f, inner = wrap("thought", start=(S1, S2), end=(E1, E2))
    for t in (5, 6, 7, 8):
        f.feed(t)
    f.feed(E1)
    f.feed(E2)
    check("active", f.state == "active")
    f.feed(42)
    check("answer fed", inner.fed == [42])


def test_make_thought_gate():
    print("make_thought_gate: prompt-tail initial state derivation")
    tok = FakeTok({"<|channel>": [OP], "<channel|>": [CL],
                   "[THINK]": [S1, S2], "[/THINK]": [E1, E2]})
    g = make_thought_gate("...<|turn>model\n", tok, "<|channel>", "<channel|>",
                          "thought\n")
    check("plain turn -> armed", g.initial == "armed")
    g = make_thought_gate("...<|channel>thought\n<channel|>", tok,
                          "<|channel>", "<channel|>", "thought\n")
    check("closed prefill -> active", g.initial == "active")
    g = make_thought_gate("...<|channel>thought\n", tok, "<|channel>",
                          "<channel|>", "thought\n")
    check("open prefill -> thought", g.initial == "thought")
    g = make_thought_gate("...<|channel>", tok, "<|channel>", "<channel|>",
                          "thought\n")
    check("bare opener -> thought", g.initial == "thought")
    g = make_thought_gate("...[THINK]", tok, "[THINK]", "[/THINK]")
    check("mistral opener -> thought", g.initial == "thought"
          and g.start_ids == (S1, S2))
    check("no tags -> None", make_thought_gate("x", tok, "", "") is None)


def test_leading_char_gated():
    print("LeadingCharacterFilter under the gate: pins first ANSWER char")
    class Tok:
        eos_token_id = 0
        def get_id_to_piece_list(self):
            return ["{", " own", "abc"]
    lead = LeadingCharacterFilter(None, Tok(), "{")
    f = ThoughtPhaseFilter(lead, ThoughtGateSpec((OP,), (CL,), "armed"))
    f.begin("")
    logits = torch.zeros(3)
    f.feed(OP)
    f.feed(1)                                    # thought token " own"
    check("thought does not satisfy lead", lead._done is False)
    out = f.mask_logits(logits)
    check("thought mask unconstrained", out is logits)
    f.feed(CL)
    # Regression: the batch mask builder calls is_completed() on every active
    # step. The gate used to call inner.is_completed() unconditionally, but
    # LeadingCharacterFilter has no such method -> AttributeError -> the lead
    # constraint was dropped for the whole generation. Must not raise, and the
    # lead filter is never "completed" in the EOS-only sense.
    check("gated lead is_completed does not raise", f.is_completed() is False)
    check("lead is_completed False while pinning", lead.is_completed() is False)
    out = f.mask_logits(logits)
    check("answer mask pins {", out[0] == 0 and out[1] == float("-inf")
          and out[2] == float("-inf"))
    f.feed(0)
    check("lead done after answer token", lead._done is True)
    check("lead is_completed False when inert", lead.is_completed() is False)
    check("gated lead is_completed False when inert", f.is_completed() is False)


if __name__ == "__main__":
    for fn in (test_armed_think_then_answer, test_armed_skip_thinking,
               test_armed_stray_closer, test_initial_thought,
               test_initial_active, test_clone_independence,
               test_reset_refeed_resync, test_multitoken_tags,
               test_closer_spans_trim_window, test_make_thought_gate,
               test_leading_char_gated):
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
