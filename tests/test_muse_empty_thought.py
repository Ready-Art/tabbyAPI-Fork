"""CPU tests for the Muse/Amuse thought-stripping fix (_muse_restore_empty_thought).

Thought-stripped history renders answer-only to=user turns (no to=self block),
off-distribution for a think-then-answer model and a repetition amplifier. The
fix inserts an empty to=self channel before each history answer turn lacking one,
without doubling turns that kept their reasoning.

Usage: cd tabbyAPI-Fork && python tests/test_muse_empty_thought.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from endpoints.OAI.utils.chat_completion import (
    _muse_restore_empty_thought, _MUSE_EMPTY_THOUGHT, _MUSE_ANSWER_HDR)

U = "<|start|>user<|message|>"
EOT = "<|eot|>"
EOM = "<|eom|>"
SELF = "<|start|>assistant to=self<|message|>"


def test_stripped_history_gets_empty_thought():
    p = f"{U}hi{EOT}{_MUSE_ANSWER_HDR}hello{EOT}{U}again{EOT}{_MUSE_ANSWER_HDR}world{EOT}"
    out = _muse_restore_empty_thought(p)
    assert out.count(_MUSE_EMPTY_THOUGHT) == 2, out
    assert f"{_MUSE_EMPTY_THOUGHT}{_MUSE_ANSWER_HDR}hello{EOT}" in out
    assert f"{_MUSE_EMPTY_THOUGHT}{_MUSE_ANSWER_HDR}world{EOT}" in out
    print("PASS stripped history answer turns get an empty to=self block")


def test_reasoning_history_not_doubled():
    p = f"{SELF}thinking{EOM}{_MUSE_ANSWER_HDR}hello{EOT}"
    out = _muse_restore_empty_thought(p)
    assert out == p, "reasoning-bearing turn must be unchanged"
    assert _MUSE_EMPTY_THOUGHT not in out
    print("PASS turns already preceded by <|eom|> are not doubled")


def test_idempotent():
    p = f"{U}hi{EOT}{_MUSE_ANSWER_HDR}hello{EOT}"
    once = _muse_restore_empty_thought(p)
    twice = _muse_restore_empty_thought(once)
    assert once == twice, "second pass must not add another thought block"
    print("PASS idempotent")


def test_mixed_history():
    p = (f"{U}a{EOT}{SELF}think{EOM}{_MUSE_ANSWER_HDR}kept{EOT}"
         f"{U}b{EOT}{_MUSE_ANSWER_HDR}stripped{EOT}")
    out = _muse_restore_empty_thought(p)
    assert out.count(_MUSE_EMPTY_THOUGHT) == 1, out
    assert f"{SELF}think{EOM}{_MUSE_ANSWER_HDR}kept{EOT}" in out
    assert f"{_MUSE_EMPTY_THOUGHT}{_MUSE_ANSWER_HDR}stripped{EOT}" in out
    print("PASS mixed history: only the stripped turn is patched")


def test_generation_opener_untouched():
    p = f"{U}hi{EOT}<|start|>assistant to=self<|message|>"
    out = _muse_restore_empty_thought(p)
    assert out == p, "the forced generation opener must not be altered"
    print("PASS generation to=self opener untouched")


if __name__ == "__main__":
    test_stripped_history_gets_empty_thought()
    test_reasoning_history_not_doubled()
    test_idempotent()
    test_mixed_history()
    test_generation_opener_untouched()
    print("ALL CPU TESTS PASS")
