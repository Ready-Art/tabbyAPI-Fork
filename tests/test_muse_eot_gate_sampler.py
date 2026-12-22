"""CPU end-to-end regression: MuseToolEotGate through the REAL
ExLlamaV2Sampler.sample -- the exact 2026-12-21 crash (sampler.py:478
`pt, et = f.get_next()` -> filters/base.py:50 NotImplementedError).

The gate rides the MTP drivers' ban precompute, but the PLAIN decode path
(streaming._gen_single_token -> ExLlamaV2Sampler.sample) passes the job's
whole filter list to the sampler. Two stack shapes are covered:

  * gate alone            -> the precomputed-logit-mask branch
                             (can_mask_logits / prepare_logit_mask / mask_logits)
  * gate + non-masking filter -> the allowed-token branch (the crash line,
                             requires next() / get_next())

Both must not raise and must keep the eot ids unsampleable while an
<atem:invoke> is open; with the invoke closed the constraint must lift.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from exllamav2.generator.filters import ExLlamaV2Filter
from exllamav2.generator.sampler import ExLlamaV2Sampler
from backends.exllamav2.grammar import MuseToolEotGate

VOCAB = 64
EOT = [62, 63]
OPEN = 1
CLOSE = 3
WINNER = 10


class MockTokenizer:
    def __init__(self):
        self.pieces = {
            OPEN: "<atem:invoke>",
            CLOSE: "</atem:invoke>",
            EOT[0]: "<|eot|>",
            EOT[1]: "<|eot2|>",
        }

    def get_vocab_size(self):
        return VOCAB

    def decode(self, ids, decode_special_tokens=True):
        ids = ids.view(-1).tolist() if hasattr(ids, "view") else list(ids)
        return self.pieces.get(ids[0], "t%d" % ids[0])


class PlainFilter(ExLlamaV2Filter):
    """A filter that cannot mask logits -- forces the sampler's allowed-token
    branch (the one that raised NotImplementedError pre-fix). Unconstrained.
    Inherits the base get_next() exactly like a real non-masking filter."""

    def __init__(self):
        super().__init__(None, MockTokenizer())

    def can_mask_logits(self):
        return False

    def next(self):
        return None, None


def sample_once(gate, extra):
    settings = ExLlamaV2Sampler.Settings()
    settings.temperature = 1.0
    settings.top_k = 0
    settings.top_p = 0.0
    settings.min_p = 0
    settings.token_repetition_penalty = 1.0
    settings.token_frequency_penalty = 0.0
    settings.token_presence_penalty = 0.0
    # eot ids carry the HIGHEST logits: if the constraint drops, an eot id is
    # sampled; with it active, WINNER (next-highest) must win deterministically.
    lg = torch.full((1, 1, VOCAB), -10.0, dtype=torch.float32)
    lg[0, 0, WINNER] = 0.0
    lg[0, 0, EOT[0]] = 2.0
    lg[0, 0, EOT[1]] = 1.5
    tok, _, _, prob, end_filter = ExLlamaV2Sampler.sample(
        lg, settings, torch.zeros((1, 4), dtype=torch.long), 0.5,
        MockTokenizer(), None, 0, None,
        filters=[gate] + extra, filter_prefer_eos=False)
    return int(tok[0, 0])


def run_case(name, extra):
    gate = MuseToolEotGate(None, MockTokenizer(), EOT)
    gate.feed(OPEN)
    try:
        t = sample_once(gate, extra)
    except NotImplementedError as e:
        print("FAIL %s: NotImplementedError (the 2026-12-21 crash): %s" % (name, e))
        return False, None
    ok = (t == WINNER)
    print("%s %s: sampled=%s (expect %d)" % ("PASS" if ok else "FAIL", name, t, WINNER))
    return ok, t


def main():
    results = []

    def check(name, cond):
        results.append(bool(cond))
        print("%s %s" % ("PASS" if cond else "FAIL", name))

    # 1 + 2. open invoke, both sampler branches -> eot banned, WINNER sampled.
    ok1, _ = run_case("mask_branch", [])
    results.append(ok1)
    ok2, _ = run_case("next_branch", [PlainFilter()])
    results.append(ok2)

    # 3. inert gate (no invoke open) -> no constraint, eot freely sampleable.
    g = MuseToolEotGate(None, MockTokenizer(), EOT)
    t = sample_once(g, [PlainFilter()])
    check("inert.eot_sampleable", t in EOT)

    # 4. closed invoke -> constraint lifts again.
    g2 = MuseToolEotGate(None, MockTokenizer(), EOT)
    g2.feed(OPEN)
    g2.feed(CLOSE)
    t = sample_once(g2, [PlainFilter()])
    check("closed.eot_sampleable", t in EOT)

    print("\n%d/%d passed" % (sum(results), len(results)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
