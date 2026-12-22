"""CPU unit test: MuseToolEotGate must implement the full ExLlamaV2Filter
protocol so the PLAIN decode path (ExLlamaV2Sampler.sample) can use it.

Regression for the 2026-12-21 crash (server.log request 91f7761c,
NotImplementedError in filters/base.py:50 via sampler.py:478): the gate was
added as a ban-style filter (is_ban_filter + state_clone) that rides the MTP
drivers' ban precompute, but the plain path hands EVERY job filter to
ExLlamaV2Sampler.sample. There, any filter without can_mask_logits forces the
allowed-token branch (f.get_next() -> base next() -> NotImplementedError), so
the first decode token of every Muse tool-format generation running without a
drafter killed the job and dropped the whole scheduler.

The fix mirrors exllamav2's RegexBanFilter: can_mask_logits / prepare_logit_mask
/ mask_logits for the fast path + next() enumeration as fallback.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from backends.exllamav2.grammar import MuseToolEotGate

VOCAB = 32
EOT = [30, 31]
OPEN = 1     # "<atem:invoke name=\"write_file\""
CLOSE = 3    # "</atem:invoke>"
PROSE = 4    # "hello"


class MockTokenizer:
    """Satisfies the ExLlamaV2Tokenizer contract MuseToolEotGate uses:
    decode(ids) -> str, get_vocab_size() -> int."""

    def __init__(self):
        self.pieces = {
            OPEN: '<atem:invoke name="write_file">',
            CLOSE: "</atem:invoke>",
            PROSE: "hello",
            EOT[0]: "<|eot|>",
            EOT[1]: "<|eot2|>",
        }

    def get_vocab_size(self):
        return VOCAB

    def decode(self, ids, decode_special_tokens=True):
        ids = ids.view(-1).tolist() if hasattr(ids, "view") else list(ids)
        return self.pieces.get(ids[0], "tok%d" % ids[0])


def make_gate():
    return MuseToolEotGate(None, MockTokenizer(), EOT)


def main():
    results = []

    def check(name, cond):
        results.append(bool(cond))
        print("%s %s" % ("PASS" if cond else "FAIL", name))

    # --- inert (no open invoke): no constraint in any protocol form ---
    g = make_gate()
    check("inert.can_mask_logits", g.can_mask_logits() is True)
    check("inert.use_background_worker", g.use_background_worker() is False)
    check("inert.prepare_logit_mask", g.prepare_logit_mask() is True)
    check("inert.mask_logits_noop",
          torch.equal(g.mask_logits(torch.zeros(VOCAB)), torch.zeros(VOCAB)))
    check("inert.allow_mask_none", g.allow_mask(VOCAB) is None)
    check("inert.next_none", g.next() == (None, None))
    check("inert.get_next_mask", g.get_next(mask=True) is True)
    check("inert.get_next_plain", g.get_next() == (None, None))

    # --- open invoke: the eot tokens are banned ---
    g.feed(OPEN)
    check("open.depth", g.depth == 1)
    lg = g.mask_logits(torch.zeros(VOCAB))
    check("open.mask_bans_eot",
          all(lg[i] == -1e30 for i in EOT) and lg[PROSE] == 0.0)
    allow = g.allow_mask(VOCAB)
    check("open.allow_mask", allow is not None
          and not bool(allow[EOT[0]]) and not bool(allow[EOT[1]])
          and bool(allow[PROSE]))
    pt, et = g.next()
    check("open.next_excludes_eot",
          et is None and pt is not None and len(pt) == VOCAB - len(EOT)
          and all(i not in pt for i in EOT) and PROSE in pt)
    check("open.get_next_plain", g.get_next() is not None)
    check("open.get_next_mask", g.get_next(mask=True) is True)

    # --- nested invokes: banned until every level closes ---
    g.feed(OPEN)
    check("nested.still_banned", g.depth == 2 and g._banned() == EOT)
    g.feed(CLOSE)
    check("nested.one_left", g.depth == 1 and g._banned() == EOT)
    g.feed(CLOSE)
    check("nested.closed", g.depth == 0 and g._banned() == ())

    # --- state_clone carries protocol state (MTP precompute path) ---
    g2 = make_gate()
    g2.feed(OPEN)
    c = g2.state_clone()
    check("clone.banned", c.depth == 1 and c._banned() == EOT)
    check("clone.mask_matches",
          torch.equal(c.mask_logits(torch.zeros(VOCAB)),
                      g2.mask_logits(torch.zeros(VOCAB))))
    check("apply_ban_returns", c.apply_ban(torch.zeros(VOCAB)) is not None)

    # --- the exact crash sequence: the sampler's protocol calls on the gate,
    #     in both branches, from inert through gated states ---
    g3 = make_gate()
    # Mask branch (all filters can_mask_logits, (1,1) logits): the sampler
    # asserts get_next(mask=True) is True, then applies mask_logits(flat).
    check("sampler.mask_assert_inert", g3.get_next(mask=True) is True)
    g3.feed(OPEN)
    check("sampler.mask_assert_open", g3.get_next(mask=True) is True)
    # Non-mask branch (some other filter in the stack cannot mask): the
    # sampler calls f.get_next() -> next(). Pre-fix this raised
    # NotImplementedError from filters/base.py and terminated the job.
    for _ in range(2):
        g3.get_next()

    print("\n%d/%d passed" % (sum(results), len(results)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
