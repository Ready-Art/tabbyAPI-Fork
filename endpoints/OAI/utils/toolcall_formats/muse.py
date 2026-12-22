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

    xlogger.debug(
        f"muse: Parsed {len(results)} tool calls",
        {"raw_text": text, "results": results},
    )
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

    def __init__(self, start_in_reasoning: bool = False):
        self.buf = ""
        self.in_body = False
        self.recipient = None
        if start_in_reasoning:
            self.in_body = True
            self.recipient = "self"

    def _emit(self, body: str, reasoning_out: list, content_out: list, tool_out: list):
        if not body:
            return
        if self.recipient == "self":
            reasoning_out.append(body)
        elif self.recipient in _CONTENT_RECIPIENTS:
            content_out.append(body)
        else:
            tool_out.append(body)

    def _start_channel(self, recipient: str):
        self.recipient = recipient.strip()
        self.in_body = True

    def feed(self, text: str):
        self.buf += text
        reasoning_out: list[str] = []
        content_out: list[str] = []
        tool_out: list[str] = []

        while self.buf:
            if not self.in_body:
                m = _HEADER.search(self.buf)
                if not m:
                    # No complete header yet. Keep from the EARLIEST potential header
                    # start ("<|start|>" or " to=") so a header split across chunks is
                    # not truncated; discard only preamble before it.
                    starts = [p for p in (self.buf.find("<|start|>"),
                                          self.buf.find(" to=")) if p >= 0]
                    if starts:
                        cut = min(starts)
                        if cut > 0:
                            self.buf = self.buf[cut:]
                    else:
                        # No header start visible: retain a tail that could begin one
                        # (partial "<|start|>" or " to="), drop the rest.
                        keep = max(self.buf.rfind("<"), self.buf.rfind(" "))
                        if keep > 0:
                            self.buf = self.buf[keep:]
                    break
                self._emit(self.buf[: m.start()], reasoning_out, content_out, tool_out)
                self.buf = self.buf[m.end():]
                self._start_channel(m.group(1))
                continue

            # in_body: the channel ends at the earliest closer OR next channel header.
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

            # Neither boundary yet: emit the safe prefix, holding back a possible
            # partial closer or partial next header.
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
        self.buf = ""
        self.in_body = False
        self.recipient = None
        return "".join(reasoning_out), "".join(content_out), "".join(tool_out)


# Backwards-compatible alias (content-phase only usage).
MuseContentFilter = MuseChannelParser