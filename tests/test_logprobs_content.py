"""CPU-only tests for exl2 handle_logprobs OAI content translation (batch logprobs).

Run: ../venv/bin/python tests/test_logprobs_content.py
No GPU / model needed.
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from common import model  # noqa: F401 - initialize backend imports (circular-import entry)
from backends.exllamav2.model import ExllamaV2Container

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


# Real tokenizers' piece lists cover every id (extended ids included); the
# extended_id_to_piece dict only overrides the display piece.
PIECES = [chr(ord("a") + i % 26) for i in range(128)]


class FakeTok:
    extended_id_to_piece = {100: "<|ext|>"}

    def get_id_to_piece_list(self, special):
        return PIECES


def container():
    c = ExllamaV2Container.__new__(ExllamaV2Container)
    c.tokenizer = FakeTok()
    return c


def test_batch_chunk_selected_not_top1():
    print("batch chunk: selected-token prob used even when not top-1")
    c = container()
    result = {
        "token_ids": torch.tensor([[2]], dtype=torch.long),
        "top_k_tokens": torch.tensor([[[0, 1, 2]]], dtype=torch.long),
        "top_k_probs": torch.tensor([[[0.6, 0.3, 0.1]]], dtype=torch.float),
        "token_probs": torch.tensor([[0.1]], dtype=torch.float),
    }
    gen = {}
    c.handle_logprobs(result, gen)
    content = gen.get("logprobs_content")
    check("content present", content is not None and len(content) == 1)
    e = content[0]
    check("token str", e.token == "c")
    check("token_id", e.token_id == 2)
    check("selected logprob", abs(e.logprob - math.log(0.1)) < 1e-5)
    check("top leaves", len(e.top_logprobs) == 3)
    check("leaf order", [l.token_id for l in e.top_logprobs] == [0, 1, 2])
    check("leaf logprob", abs(e.top_logprobs[0].logprob - math.log(0.6)) < 1e-5)
    check("legacy logprobs dict kept", "logprobs" in gen and "a" in gen["logprobs"])


def test_scalar_multi_token_chunk():
    print("scalar chunk: (1,n) probs + (1,n,k) top-k -> n content entries")
    c = container()
    result = {
        "token_ids": torch.tensor([[0, 1]], dtype=torch.long),
        "top_k_tokens": torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long),
        "top_k_probs": torch.tensor([[[0.9, 0.1], [0.8, 0.2]]], dtype=torch.float),
        "token_probs": torch.tensor([[0.9, 0.8]], dtype=torch.float),
    }
    gen = {}
    c.handle_logprobs(result, gen)
    content = gen.get("logprobs_content")
    check("two entries", content is not None and len(content) == 2)
    check("entry0", content[0].token == "a"
          and abs(content[0].logprob - math.log(0.9)) < 1e-5)
    check("entry1", content[1].token == "b"
          and abs(content[1].logprob - math.log(0.8)) < 1e-5)


def test_forced_token_skipped():
    print("forced token (no distribution reported): no content entry")
    c = container()
    result = {"token_ids": torch.tensor([[3]], dtype=torch.long)}
    gen = {}
    c.handle_logprobs(result, gen)
    check("no logprobs_content", "logprobs_content" not in gen)
    check("no legacy logprobs", "logprobs" not in gen)


def test_zero_prob_clamp():
    print("zero probs clamp to -1000 (JSON-safe)")
    c = container()
    result = {
        "token_ids": torch.tensor([[1]], dtype=torch.long),
        "top_k_tokens": torch.tensor([[[1, 0]]], dtype=torch.long),
        "top_k_probs": torch.tensor([[[1.0, 0.0]]], dtype=torch.float),
        "token_probs": torch.tensor([[1.0]], dtype=torch.float),
    }
    gen = {}
    c.handle_logprobs(result, gen)
    e = gen["logprobs_content"][0]
    check("selected logprob 0", e.logprob == 0.0)
    check("zero leaf clamped", e.top_logprobs[1].logprob == -1000.0)


def test_extended_vocab_piece():
    print("extended-vocab id uses extended_id_to_piece")
    c = container()
    result = {
        "token_ids": torch.tensor([[100]], dtype=torch.long),
        "top_k_tokens": torch.tensor([[[100]]], dtype=torch.long),
        "top_k_probs": torch.tensor([[[1.0]]], dtype=torch.float),
        "token_probs": torch.tensor([[1.0]], dtype=torch.float),
    }
    gen = {}
    c.handle_logprobs(result, gen)
    check("ext piece", gen["logprobs_content"][0].token == "<|ext|>")


def test_empty_ids():
    print("empty token_ids (eos flush): no crash, no content")
    c = container()
    result = {"token_ids": torch.empty((1, 0), dtype=torch.long)}
    gen = {}
    c.handle_logprobs(result, gen)
    check("no content", "logprobs_content" not in gen)


if __name__ == "__main__":
    for fn in (test_batch_chunk_selected_not_top1, test_scalar_multi_token_chunk,
               test_forced_token_skipped, test_zero_prob_clamp,
               test_extended_vocab_piece, test_empty_ids):
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
