import os
import re
import json
from common.logger import xlogger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import coerce_param_value

"""
Muse-Glimmer (meta-models/Muse-Glimmer-1.5-30B) - channel + atem-XML syntax.

The model emits a sequence of assistant channels after the generation prompt
(which ends at "<|start|>assistant"):

    <|start|>assistant to=self<|message|>{reasoning}<|eom|>        (private reasoning)
    <|start|>assistant to=user<|message|>{answer}<|eot|>           (final answer)
    <|start|>assistant to=commentary<|message|>{text}<|eom|>       (side commentary)
    <|start|>assistant to=<tool_name><|message|>{atem}<|eom|>      (tool call)

where {atem} is:

    <atem:function_calls>
    <atem:invoke name="tool_name">
    <atem:parameter name="key">value</atem:parameter>
    ...
    </atem:invoke>
    </atem:function_calls>

Reasoning (the "to=self" channel) is split out by the generic reasoning collector
via reasoning_start_token=" to=self<|message|>" / reasoning_end_token="<|eom|>".
The remaining channels are routed by MuseContentFilter: user/commentary -> content,
any other recipient -> a tool call parsed from its atem block.

Tool calls are channel-based (not a single repeated tag), so the generic tag splitter
is disabled for this format (TOOLCALL_START/END = None) and MuseContentFilter handles
tool routing instead; parse_toolcalls() parses the accumulated tool-channel bodies.
"""

# Channel-based: no single repeated tool tag for the generic stream splitter.
TOOLCALL_START = None
TOOLCALL_END = None

_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', re.DOTALL)
_PARAM = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', re.DOTALL)

# Channel header: optional "<|start|>assistant" prefix (the first channel after the
# generation prompt omits it), then " to=<recipient><|message|>".
_HEADER = re.compile(r"(?:<\|start\|>assistant)?\s*to=([^<]*?)<\|message\|>")
_CLOSERS = ("<|eom|>", "<|eot|>")
_CONTENT_RECIPIENTS = ("user", "commentary")

# Opt-in channel diagnostic: EXL2_MUSE_CHANNEL_DBG=1 logs WHICH recipients open/close
# and body LENGTHS -- never any generated text. Localizes "reply lands in the thought
# block" without capturing output: if only recipient='self' ever opens, the model never
# left the thought channel; if 'user' opens but the reply still shows as reasoning, the
# routing is at fault instead.
_CHAN_DBG = os.environ.get("EXL2_MUSE_CHANNEL_DBG", "0") == "1"


def parse_toolcalls(text: str) -> list[ToolCall]:
    """Parse atem:invoke blocks from accumulated Muse tool-channel bodies."""
    results = []
    for fm in _INVOKE.finditer(text):
        func_name = fm.group(1)
        func_body = fm.group(2)
        args: dict[str, any] = {}
        for pm in _PARAM.finditer(func_body):
            key = pm.group(1).strip()
            val = coerce_param_value(pm.group(2).strip())
            args[key] = val
        args_json = json.dumps(args, ensure_ascii=False)
        results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))

    # Truncation salvage: the turn ended (EOS / token limit) before the invoke
    # closed, so _INVOKE found nothing. Recover the open invoke's parameters
    # instead of dropping the whole call -- a long write_file cut mid-content
    # still yields its path + content so the client can run it rather than loop
    # on "could not be parsed" / a required-field 422. Completed parameters are
    # taken in full; the unfinished trailing parameter keeps its partial value
    # (a partial write beats a doomed path-only call that 422s and retries).
    if not results:
        om = re.search(r'<atem:invoke\s+name="([^"]+)"\s*>', text)
        if om:
            func_body = text[om.end():]
            args = {}
            for pm in _PARAM.finditer(func_body):
                key = pm.group(1).strip()
                val = coerce_param_value(pm.group(2).strip())
                args[key] = val
            # Trailing parameter left open by the truncation: keep its partial
            # value (the last opening tag with no closing tag after it).
            last_open = None
            for pm in re.finditer(r'<atem:parameter\s+name="([^"]+)"\s*>', func_body):
                last_open = pm
            if last_open is not None:
                tail = func_body[last_open.end():]
                if "</atem:parameter>" not in tail:
                    args[last_open.group(1).strip()] = coerce_param_value(tail.strip())
            if args:
                results.append(ToolCall(function=Tool(
                    name=om.group(1), arguments=json.dumps(args, ensure_ascii=False))))

    xlogger.debug(f"muse: Parsed {len(results)} tool calls")
    return results


def _partial_closer_len(buf: str) -> int:
    """Longest suffix of buf that is a proper prefix of a channel closer (hold back
    so a closer split across chunks is not emitted as content)."""
    hold = 0
    for c in _CLOSERS:
        for k in range(1, len(c)):
            if buf.endswith(c[:k]) and k > hold:
                hold = k
    return hold


_ASSISTANT = "<|start|>assistant"
_MESSAGE = "<|message|>"
_MARKERS = ("<|start|>", " to=") + _CLOSERS
# Upper bound on a retained partial header: " to=" + recipient + "<|message|>".
# Recipients are channel names / tool names, so this is generous; it exists to make
# the retained tail O(1) regardless of what the payload contains.
_MAX_HEADER_TAIL = 512


def _viable_header_tail(rest: str, need_to: bool) -> bool:
    """Can ``rest`` still grow into the remainder of a channel header?

    The recipient is ``[^<]*``, so a candidate dies as soon as a '<' appears that
    cannot begin '<|message|>'. That is what makes the hold bounded on real tool
    payloads (HTML/JSON are full of '<')."""
    if need_to:
        rest = rest.lstrip()
        if "to=".startswith(rest):
            return True
        if not rest.startswith("to="):
            return False
        rest = rest[3:]
    lt = rest.find("<")
    return lt == -1 or _MESSAGE.startswith(rest[lt:])


def _partial_marker_len(buf: str) -> int:
    """Longest suffix of buf that is a PROPER prefix of a boundary marker.

    Covers markers split across chunks ("<|st", " t", "<|eo") -- without this a
    partial opener is dropped as preamble and the channel is never recognised."""
    hold = 0
    n = len(buf)
    for m in _MARKERS:
        for k in range(min(len(m) - 1, n), hold, -1):
            if buf.endswith(m[:k]):
                hold = k
                break
    return hold


def _partial_header_len(buf: str) -> int:
    """Longest suffix of buf that could still grow into a channel boundary.

    Two parts, both O(1)-bounded: a proper prefix of a marker, and a COMPLETE
    marker start whose header is still viable (recipient is ``[^<]*``, so it dies
    at the first '<' that cannot begin '<|message|>'), capped at _MAX_HEADER_TAIL.

    Replaces holding everything from the FIRST '<|start|>' / LAST ' to=' with no
    viability test and no cap, which could retain an unbounded tail: safe == 0,
    nothing emitted, buf growing every chunk, and every later feed re-scanning the
    whole accumulated body with find/rfind plus the header regex."""
    n = len(buf)
    hold = _partial_marker_len(buf)
    p = buf.rfind(" to=")
    if p != -1 and n - p <= _MAX_HEADER_TAIL \
            and _viable_header_tail(buf[p + 4:], False):
        hold = max(hold, n - p)
    p = buf.rfind("<|start|>")
    if p != -1 and n - p <= _MAX_HEADER_TAIL:
        tail = buf[p:]
        if _ASSISTANT.startswith(tail):
            hold = max(hold, n - p)
        elif tail.startswith(_ASSISTANT) \
                and _viable_header_tail(tail[len(_ASSISTANT):], True):
            hold = max(hold, n - p)
    return hold


def trailing_open_recipient(prompt: str):
    """Recipient of the channel the prompt ends inside, if any. An assistant-prefill
    continuation ends mid-channel (its last channel header has no closer after it),
    so the generated stream begins with bare body text and NO fresh header. The
    parser must start in that channel or it drops the continuation as header-less
    preamble ("(nothing)"). Returns None when the prompt does not end in an open
    channel (normal generation prompt)."""
    last = None
    for m in _HEADER.finditer(prompt):
        last = m
    if last is None:
        return None
    tail = prompt[last.end():]
    if any(c in tail for c in _CLOSERS):
        return None
    return last.group(1).strip() or None


class MuseChannelParser:
    """Stateful parser for the FULL Muse channel stream (reasoning + content + tools).

    feed(text) -> (reasoning_delta, content_delta, tool_delta). Routes each channel by
    recipient: "self" -> reasoning, "user"/"commentary" -> content, anything else -> a
    tool call. Strips channel headers/closers; robust to headers/closers split across
    streaming chunks (the opener " to=self<|message|>" spans multiple tokens, so the
    generic per-chunk think-tag splitter cannot be used for Muse).

    start_in_reasoning=True models force_thought_block having prefilled the "to=self"
    opener into the prompt: the stream then begins with the reasoning body directly.
    """

    def __init__(self, start_in_reasoning: bool = False, initial_recipient: str = None):
        self.buf = ""
        self.in_body = False
        self.recipient = None
        # True once any channel has been opened (or was prefilled open). Bare prose
        # AFTER a channel closes is the answer, not preamble -- see feed().
        self._had_channel = bool(start_in_reasoning or initial_recipient)
        if _CHAN_DBG:
            # Proves the parser is in use even when the stream carries NO markers
            # (a prefilled channel is seeded here, not via _start_channel).
            print(f"[muse-chan] parser init start_in_reasoning={start_in_reasoning} "
                  f"initial_recipient={initial_recipient!r}", flush=True)
        self._dbg_chars = 0
        self._dbg_opens = 0
        # Cumulative routed totals (feed + flush). Counting only what flush emits
        # under-reports: the body is normally streamed during feed().
        self._dbg_r = 0
        self._dbg_c = 0
        self._dbg_t = 0
        if start_in_reasoning:
            self.in_body = True
            self.recipient = "self"
        elif initial_recipient:
            # Prefill continuation: the prompt already opened this channel, so the
            # stream begins with its body directly (no fresh header to parse).
            self.in_body = True
            self.recipient = initial_recipient

    def _emit(self, body: str, reasoning_out: list, content_out: list, tool_out: list):
        if not body:
            return
        if self.recipient == "self":
            reasoning_out.append(body)
            if _CHAN_DBG:
                self._dbg_r += len(body)
        elif self.recipient in _CONTENT_RECIPIENTS:
            content_out.append(body)
            if _CHAN_DBG:
                self._dbg_c += len(body)
        else:
            tool_out.append(body)
            if _CHAN_DBG:
                self._dbg_t += len(body)

    def _start_channel(self, recipient: str):
        self.recipient = recipient.strip()
        self.in_body = True
        self._had_channel = True
        if _CHAN_DBG:
            # Metadata only: which recipient opened. Never any body text.
            self._dbg_opens += 1
            print(f"[muse-chan] open recipient={self.recipient!r}", flush=True)

    def feed(self, text: str):
        # Work on a LOCAL buffer: `self.buf += text` is an attribute concat, which
        # CPython cannot do in place (refcount > 1), so it copies the whole retained
        # buffer on every chunk. With a bounded tail that is cheap; keeping it local
        # makes the cost independent of how the attribute is referenced.
        buf = self.buf + text
        if _CHAN_DBG:
            self._dbg_chars += len(text)
        reasoning_out: list[str] = []
        content_out: list[str] = []
        tool_out: list[str] = []

        while buf:
            if not self.in_body:
                m = _HEADER.search(buf)
                if not m:
                    # No complete header yet. Keep a bounded tail that could still
                    # BECOME one, and route the rest instead of discarding it.
                    #
                    # After a thought channel closes, Muse tunes routinely write the
                    # ANSWER as bare prose with no fresh "<|start|>assistant to=user"
                    # header. Dropping that as "preamble" silently deleted the reply
                    # (thought visible, reply empty). Treat post-close header-less body
                    # as CONTENT -- the answer channel is the only place bare prose can
                    # legitimately belong once reasoning has ended. Before any channel
                    # has opened it is still genuine preamble and is dropped.
                    keep = _partial_header_len(buf)
                    body = buf[: len(buf) - keep] if keep else buf
                    if body and self._had_channel:
                        content_out.append(body)
                    buf = buf[len(buf) - keep:] if keep else ""
                    break
                self._emit(buf[: m.start()], reasoning_out, content_out, tool_out)
                buf = buf[m.end():]
                self._start_channel(m.group(1))
                continue

            # in_body: the channel ends at the earliest closer OR next channel header.
            c_idx, c_len = -1, 0
            for c in _CLOSERS:
                p = buf.find(c)
                if p != -1 and (c_idx == -1 or p < c_idx):
                    c_idx, c_len = p, len(c)
            hm = _HEADER.search(buf)
            h_idx = hm.start() if hm else -1

            if c_idx != -1 and (h_idx == -1 or c_idx <= h_idx):
                if _CHAN_DBG:
                    print(f"[muse-chan] close recipient={self.recipient!r} "
                          f"body_chars={c_idx}", flush=True)
                self._emit(buf[:c_idx], reasoning_out, content_out, tool_out)
                buf = buf[c_idx + c_len:]
                self.in_body = False
                self.recipient = None
                continue
            if hm:
                self._emit(buf[:h_idx], reasoning_out, content_out, tool_out)
                buf = buf[hm.end():]
                self._start_channel(hm.group(1))
                continue

            # Neither boundary yet: emit the safe prefix, holding back only a tail
            # that could still become a closer or a header. Both are O(1)-bounded, so
            # the retained buffer -- and therefore the per-chunk scan cost -- cannot
            # grow with the length of the tool payload.
            hold = _partial_header_len(buf)
            safe = len(buf) - hold
            if safe > 0:
                self._emit(buf[:safe], reasoning_out, content_out, tool_out)
                buf = buf[safe:]
            break

        self.buf = buf
        return "".join(reasoning_out), "".join(content_out), "".join(tool_out)

    def flush(self):
        """End of stream: emit any remaining buffered body (strip a trailing closer)."""
        reasoning_out: list[str] = []
        content_out: list[str] = []
        tool_out: list[str] = []
        body = self.buf
        for c in _CLOSERS:
            if body.endswith(c):
                body = body[: -len(c)]
                break
        if self.in_body:
            self._emit(body, reasoning_out, content_out, tool_out)
        if _CHAN_DBG:
            # Summary: how much text arrived, how many channel headers were seen, and
            # where it was routed. opens=0 with reasoning_chars>0 means the model never
            # left the prefilled thought channel -- no marker ever arrived.
            print(f"[muse-chan] flush chars={self._dbg_chars} opens={self._dbg_opens} "
                  f"reasoning_chars={self._dbg_r} content_chars={self._dbg_c} "
                  f"tool_chars={self._dbg_t} end_in_body={self.in_body} "
                  f"last_recipient={self.recipient!r}", flush=True)
        self.buf = ""
        self.in_body = False
        self.recipient = None
        return "".join(reasoning_out), "".join(content_out), "".join(tool_out)


# Backwards-compatible alias (content-phase only usage).
MuseContentFilter = MuseChannelParser