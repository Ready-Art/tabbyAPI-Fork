"""MuseChannelParser regression + differential tests (CPU only, no model/GPU).

The parser is the ONLY per-chunk parser on the Muse path (TOOLCALL_START/END are
None and use_think is False for Muse, so the generic tag splitter is bypassed).
Its retained buffer must stay O(1): the old hold-back retained everything from the
first "<|start|>" / last " to=" with no viability test and no cap, so a tool payload
containing those literals pinned the buffer and every later chunk re-scanned the
whole accumulated body.

Run: venv/bin/python -m unittest tests.test_muse_channel_parser
"""
import random
import time
import unittest

from endpoints.OAI.utils.toolcall_formats.muse import (
    MuseChannelParser,
    _MAX_HEADER_TAIL,
    _partial_closer_len,
    _HEADER,
    _CLOSERS,
)


class OldParser(MuseChannelParser):
    """Verbatim pre-fix feed(), kept as a differential reference."""

    def feed(self, text: str):
        self.buf += text
        reasoning_out, content_out, tool_out = [], [], []
        while self.buf:
            if not self.in_body:
                m = _HEADER.search(self.buf)
                if not m:
                    starts = [p for p in (self.buf.find("<|start|>"),
                                          self.buf.find(" to=")) if p >= 0]
                    if starts:
                        cut = min(starts)
                        if cut > 0:
                            self.buf = self.buf[cut:]
                    else:
                        keep = max(self.buf.rfind("<"), self.buf.rfind(" "))
                        if keep > 0:
                            self.buf = self.buf[keep:]
                    break
                self._emit(self.buf[: m.start()], reasoning_out, content_out, tool_out)
                self.buf = self.buf[m.end():]
                self._start_channel(m.group(1))
                continue
            c_idx, c_len = -1, 0
            for c in _CLOSERS:
                p = self.buf.find(c)
                if p != -1 and (c_idx == -1 or p < c_idx):
                    c_idx, c_len = p, len(c)
            hm = _HEADER.search(self.buf)
            h_idx = hm.start() if hm else -1
            if c_idx != -1 and (h_idx == -1 or c_idx <= h_idx):
                self._emit(self.buf[:c_idx], reasoning_out, content_out, tool_out)
                self.buf = self.buf[c_idx + c_len:]
                self.in_body = False
                self.recipient = None
                continue
            if hm:
                self._emit(self.buf[:h_idx], reasoning_out, content_out, tool_out)
                self.buf = self.buf[hm.end():]
                self._start_channel(hm.group(1))
                continue
            hold = _partial_closer_len(self.buf)
            nxt = self.buf.find("<|start|>")
            if nxt != -1:
                hold = max(hold, len(self.buf) - nxt)
            to = self.buf.rfind(" to=")
            if to != -1:
                hold = max(hold, len(self.buf) - to)
            safe = len(self.buf) - hold
            if safe > 0:
                self._emit(self.buf[:safe], reasoning_out, content_out, tool_out)
                self.buf = self.buf[safe:]
            break
        return "".join(reasoning_out), "".join(content_out), "".join(tool_out)


def drain(cls, stream, chunks, start_in_reasoning=False):
    p = cls(start_in_reasoning)
    r = c = t = ""
    maxbuf = 0
    for pc in chunks:
        a, b, d = p.feed(pc)
        r += a
        c += b
        t += d
        maxbuf = max(maxbuf, len(p.buf))
    a, b, d = p.flush()
    return r + a, c + b, t + d, maxbuf


def chunked(s, size, offset=0):
    out = []
    if offset:
        out.append(s[:offset])
    i = offset
    while i < len(s):
        out.append(s[i:i + size])
        i += size
    return out


STREAM = (
    "<|start|>assistant to=self<|message|>I should write the file.<|eom|>"
    "<|start|>assistant to=user<|message|>Here it is.<|eot|>"
    '<|start|>assistant to=write_file<|message|><atem:function_calls>'
    '<atem:invoke name="write_file"><atem:parameter name="path">/tmp/a.html'
    '</atem:parameter><atem:parameter name="content"><div>hi</div>'
    "</atem:parameter></atem:invoke></atem:function_calls><|eom|>"
    "<|start|>assistant to=commentary<|message|>done<|eot|>"
)


class TestMuseChannelParser(unittest.TestCase):
    def test_routing(self):
        r, c, t, _ = drain(MuseChannelParser, STREAM, [STREAM])
        self.assertEqual(r, "I should write the file.")
        self.assertEqual(c, "Here it is.done")
        self.assertIn('<atem:invoke name="write_file">', t)

    def test_start_in_reasoning(self):
        body = "thinking out loud<|eom|><|start|>assistant to=user<|message|>answer<|eot|>"
        r, c, t, _ = drain(MuseChannelParser, body, [body], start_in_reasoning=True)
        self.assertEqual(r, "thinking out loud")
        self.assertEqual(c, "answer")
        self.assertEqual(t, "")

    def test_differential_every_split(self):
        """Old vs new must agree for every chunk size and every first-split offset."""
        for size in range(1, 12):
            for off in range(0, min(len(STREAM), 40)):
                ch = chunked(STREAM, size, off)
                old = drain(OldParser, STREAM, ch)
                new = drain(MuseChannelParser, STREAM, ch)
                self.assertEqual(old[:3], new[:3],
                                 f"size={size} off={off}\nold={old[:3]}\nnew={new[:3]}")

    def test_differential_random_chunking(self):
        rng = random.Random(1234)
        for trial in range(200):
            ch, i = [], 0
            while i < len(STREAM):
                n = rng.randint(1, 9)
                ch.append(STREAM[i:i + n])
                i += n
            self.assertEqual(drain(OldParser, STREAM, ch)[:3],
                             drain(MuseChannelParser, STREAM, ch)[:3], f"trial={trial}")

    def test_literal_payload_not_pinned(self):
        """A payload containing the header literals must still stream out."""
        opener = '<|start|>assistant to=write_file<|message|>'
        for lit in (" to=", "<|start|>", " to=x", "<|start|>junk"):
            body = "<div>before</div>" + lit + "<div>after</div>" * 400
            stream = opener + body + "<|eom|>"
            # deliver the BODY literal intact in one feed, as a real token would
            i = len(opener) + body.index(lit)
            ch = chunked(stream[:i], 4) + [lit] + chunked(stream[i + len(lit):], 4)
            r, c, t, maxbuf = drain(MuseChannelParser, stream, ch)
            self.assertEqual(t, body, f"lit={lit!r} lost payload")
            self.assertLessEqual(maxbuf, _MAX_HEADER_TAIL + 8,
                                 f"lit={lit!r} buffer grew to {maxbuf}")

    def test_old_parser_pins_on_literal(self):
        """Documents the defect the fix removes (old parser only)."""
        opener = '<|start|>assistant to=write_file<|message|>'
        lit = " to="
        body = "<div>x</div>" * 2000 + lit + "<div>x</div>" * 2000
        stream = opener + body
        i = len(opener) + body.index(lit)
        ch = chunked(stream[:i], 4) + [lit] + chunked(stream[i + len(lit):], 4)
        _, _, _, oldbuf = drain(OldParser, stream, ch)
        _, _, _, newbuf = drain(MuseChannelParser, stream, ch)
        self.assertGreater(oldbuf, 1000, "expected the old parser to pin")
        self.assertLessEqual(newbuf, _MAX_HEADER_TAIL + 8)

    def test_buffer_bounded_on_long_payload(self):
        body = ('<div class="a"><p>text to=none here</p></div>\n' * 4000)
        stream = '<|start|>assistant to=write_file<|message|>' + body + "<|eom|>"
        _, _, t, maxbuf = drain(MuseChannelParser, stream, chunked(stream, 4))
        self.assertEqual(t, body)
        self.assertLessEqual(maxbuf, _MAX_HEADER_TAIL + 8)

    def test_scaling_is_linear(self):
        """Per-chunk cost must not grow with payload length."""
        opener = '<|start|>assistant to=write_file<|message|>'

        def timed(n):
            body = ('<div class="a"><p>go to=the file</p></div>\n' * (n // 40 + 1))[:n]
            stream = opener + body + "<|eom|>"
            i = len(opener) + body.index(" to=")
            ch = chunked(stream[:i], 4) + [" to="] + chunked(stream[i + 4:], 4)
            t0 = time.perf_counter()
            drain(MuseChannelParser, stream, ch)
            return time.perf_counter() - t0

        small, large = timed(20000), timed(160000)
        # 8x the payload must not cost anything like 8x-squared; allow 20x slack
        # for noise/allocator effects on a shared box.
        self.assertLess(large, max(0.5, small * 20),
                        f"non-linear scaling: {small:.3f}s -> {large:.3f}s")


if __name__ == "__main__":
    unittest.main()
