"""Chat completion utilities for OAI server."""

import asyncio
import json
import pathlib
from asyncio import CancelledError
from typing import List, Optional
from fastapi import HTTPException, Request
from jinja2 import TemplateError
from common.errors import (
    ContextLengthExceededError,
    ContextLengthHTTPException,
    FullReprocessExceededError,
    FullReprocessHTTPException,
    GrammarTooComplexError,
    GrammarHTTPException,
    KeyLimitExceededError,
    KeyLimitHTTPException,
)
from common.logger import xlogger
import re

from common import model
from common.multimodal import MultimodalEmbeddingWrapper
from common.auth import check_vision_permission_sync, current_user_id
from common.vision_limiter import vision_slot
from common.embedding_stats import record_vision_request
from common.tabby_config import config
from common.networking import (
    get_context_length_generator_error,
    get_full_reprocess_generator_error,
    get_grammar_generator_error,
    get_key_limit_generator_error,
    get_generator_error,
    handle_request_error,
    DisconnectHandler,
)
from common.utils import unwrap
from endpoints.OAI.types.chat_completion import (
    ChatCompletionLogprobs,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionRespChoice,
    ChatCompletionResponse,
)
from endpoints.OAI.types.common import UsageStats
from endpoints.OAI.utils.completion import _parse_gen_request_id
from endpoints.OAI.utils.tools import (
    get_toolcall_tags,
    parse_toolcalls,
)
from endpoints.OAI.utils.toolcall_formats.muse import MuseChannelParser, trailing_open_recipient
from endpoints.OAI.utils.common_ import aggregate_usage_stats, get_usage_stats


def _start_in_reasoning_mode(prompt: str) -> bool:
    """
    Utility function to determine if the formatted prompt indicates that inference should
    start in reasoning mode.
    - the system prompt may contain instructions mentioning both tags
    - templates that force-disable thinking may force <think> </think> in the response
    - templates that force-enable thinking may force just <think>
    Best guess: check if the last occurrence of either is <think>, and not much text
    and no other <> tags follow it.
    """
    _think_prefix_max_chars = 256  # Arbitrary hard-cutoff threshold
    _tags_max_length = 32

    st = model.container.reasoning_start_token
    et = model.container.reasoning_end_token
    last_st = prompt.rfind(st)  # or -1
    last_et = prompt.rfind(et)  # or -1
    if last_st <= last_et:
        return False
    i = last_st + len(st)
    if len(prompt) - i > _think_prefix_max_chars:
        return False
    char_op = st[:1]
    char_cl = st[-1:]
    tags_pattern = char_op + r"\S{1," + str(_tags_max_length - 2) + r"}" + char_cl
    if re.search(tags_pattern, prompt[i:]):
        return False
    return True


def _compose_response(
    request_id: str,
    generations: List[dict],
    model_name: Optional[str],
    return_usage,
) -> ChatCompletionResponse:
    """
    Compose a chat completion response from generations collected in non-streaming mode.
    """

    choices = []
    for i, generation in enumerate(generations):
        message = ChatCompletionMessage(
            role="assistant",
            content=generation.get("content") or None,
            reasoning_content=generation.get("reasoning_content") or None,
            tool_calls=generation.get("tool_calls") or None,
        )

        # An aborted/disconnected generation may carry no "index" (None); the response
        # choice index is required to be an int, so fall back to the choice position
        # instead of crashing pydantic validation (debug50.txt).
        _idx = generation.get("index")
        choices.append(
            ChatCompletionRespChoice(
                index=_idx if _idx is not None else i,
                finish_reason=generation.get("finish_reason", "stop"),
                eos_reason=generation.get("eos_reason"),
                stop_str=generation.get("stop_str"),
                message=message,
                logprobs=generation.get("logprob_response"),
            )
        )

    usl = [get_usage_stats(g) for g in generations]
    usl = [u for u in usl if u is not None]
    response = ChatCompletionResponse(
        id=f"cmpl-{request_id}",
        choices=choices,
        model=model_name,
        usage=(aggregate_usage_stats(usl) if return_usage and usl else None),
    )
    return response


def _compose_serialize_stream_chunk(
    request_id: str,
    generation: Optional[dict] = None,
    model_name: Optional[str] = None,
    suppress_finish: bool = False,
) -> (str, dict, str):
    """
    Compose a chat completion stream chunk from generation produced by _chat_stream_collector

    TODO: Should maybe Pydantic, but need way to selectively avoid None fields in models to comply
          with the spec and de facto standards
    """

    finish_reason = generation.get("finish_reason") or None
    delta_content = generation.get("delta_content")
    delta_reasoning_content = generation.get("delta_reasoning_content")
    delta_tool = generation.get("delta_tool_calls")
    delta_tool_text = generation.get("delta_tool_text")
    logprobs = generation.get("logprob_response")

    delta = {}
    if delta_content:
        delta["content"] = delta_content
    if delta_reasoning_content:
        delta["reasoning_content"] = delta_reasoning_content
    if delta_tool:
        delta["tool_calls"] = delta_tool
    # Fork-specific live tool-progress field (raw tool-phase text). Standard
    # OAI clients ignore unknown delta keys; /chat renders a preparing card.
    if delta_tool_text:
        delta["tool_text"] = delta_tool_text

    choice = {
        "index": generation.get("index"),
        "delta": delta,
        "finish_reason": finish_reason if not suppress_finish else None,
    }
    if not suppress_finish and finish_reason and generation.get("eos_reason"):
        choice["eos_reason"] = generation["eos_reason"]

    if logprobs:
        choice["logprobs"] = logprobs.model_dump()

    # Only one choice in a streaming chunk
    choices = [choice]
    data = {
        "id": f"chatcmpl-{request_id}",
        "choices": choices,
    }

    if model_name:
        data["model_name"] = model_name

    # Serialize
    s = json.dumps(data, ensure_ascii=False)  # TODO: Investigate ensure_ascii

    # Check if no data
    is_empty = not delta and not (finish_reason and not suppress_finish)
    return s, data, finish_reason, is_empty


def _compose_serialize_stream_usage_chunk(
    request_id: str,
    usage_stats: UsageStats,
    usage_index: int,
    last_finish_reason: str,
    model_name: Optional[str] = None,
) -> (str, dict):
    """
    Compose a usage chunk to send at the end of a strema
    """

    # Make sure we don't break some client with empty choices list
    delta = {}
    choice = {
        "index": usage_index,
        "delta": delta,
        "finish_reason": last_finish_reason,
    }
    choices = [choice]
    data = {
        "id": f"chatcmpl-{request_id}",
        "choices": choices,
        "usage": usage_stats.model_dump(mode="json"),
    }

    if model_name:
        data["model_name"] = model_name

    # Serialize
    s = json.dumps(data, ensure_ascii=False)  # TODO: Investigate ensure_ascii
    return s, data


async def format_messages_with_template(
    messages: List[ChatCompletionMessage],
    existing_template_vars: Optional[dict] = None,
):
    """Barebones function to format chat completion messages into a prompt."""

    template_vars = unwrap(existing_template_vars, {})
    use_vision = model.container.use_vision
    mm_embeddings = MultimodalEmbeddingWrapper() if use_vision else None

    # Pre-scan: block video/audio (image-only), count images, gate per key + cap.
    num_images = 0
    for message in messages:
        if isinstance(message.content, list):
            for content in message.content:
                if content.type in ("video", "video_url", "audio", "input_audio", "audio_url"):
                    raise HTTPException(
                        400, "Only image input is supported; video and audio are disabled.")
                if content.type == "image_url":
                    if not use_vision:
                        raise HTTPException(
                            400, "Image input received but no vision model is loaded.")
                    num_images += 1
    if num_images:
        check_vision_permission_sync()
        cap = int(config.vision.vision_max_images_per_prompt or 0)
        if cap > 0 and num_images > cap:
            raise HTTPException(
                400, f"Prompt contains {num_images} images; the per-prompt limit is {cap}.")

    # Convert all messages to a dictionary representation. Image processing runs
    # under the vision concurrency + rate limiter (one slot for the whole prompt).
    message_dicts: List[dict] = []

    async def _process_messages():
        for message in messages:
            if isinstance(message.content, list):
                concatenated_content = ""
                for content in message.content:
                    if content.type == "text":
                        concatenated_content += content.text
                    elif content.type == "image_url" and mm_embeddings:
                        await mm_embeddings.add(content.image_url.url)
                        concatenated_content += mm_embeddings.text_alias[-1]

                # Convert the message content into a concatenated string
                message.content = concatenated_content

            message_dicts.append(message.model_dump(exclude_none=True))

    if num_images:
        async with vision_slot(num_images):
            await _process_messages()
        soft_tokens = sum(getattr(e, "length", 0) for e in mm_embeddings.content)
        user = current_user_id.get()
        xlogger.debug(
            f"Vision: user={user or '(anonymous)'} {num_images} images, "
            f"{soft_tokens} soft tokens")
        record_vision_request(user, num_images, soft_tokens)
    else:
        await _process_messages()

    # Pre-template: convert tool_call arguments from JSON strings to dicts.
    # OpenAI-compatible clients (Kilo, Roo, etc.) send arguments as JSON
    # strings per the OAI spec, but Qwen3-Coder's template calls
    # .items() on arguments which requires a dict/mapping.
    for msg in message_dicts:
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                func = tc.get("function", {})
                args = func.get("arguments")
                if isinstance(args, str):
                    try:
                        func["arguments"] = json.loads(args)
                        # xlogger.debug("Parsed tool call", {"func": func})
                    except (json.JSONDecodeError, ValueError):
                        xlogger.warning(
                            "Failed to parse tool_call arguments JSON "
                            "string to dict, keeping as string",
                        )

    # Get all special tokens
    special_tokens_dict = model.container.get_special_tokens()

    template_vars.update({"messages": message_dicts, **special_tokens_dict})

    prompt = await model.container.prompt_template.render(template_vars)
    return prompt, mm_embeddings, template_vars


_MUSE_ANSWER_HDR = "<|start|>assistant to=user<|message|>"
_MUSE_EMPTY_THOUGHT = "<|start|>assistant to=self<|message|><|eom|>"
_MUSE_STRIPPED_ANSWER_RE = re.compile(
    r"(?<!<\|eom\|>)" + re.escape(_MUSE_ANSWER_HDR))


def _muse_restore_empty_thought(prompt: str) -> str:
    """Insert an empty to=self thought channel before each Muse history answer
    turn that lacks one (thought-stripped history). A turn already preceded by a
    thought block (`<|eom|>`) is left untouched, so reasoning-bearing history is
    never doubled."""
    return _MUSE_STRIPPED_ANSWER_RE.sub(
        _MUSE_EMPTY_THOUGHT + _MUSE_ANSWER_HDR, prompt)


async def apply_chat_template(data: ChatCompletionRequest):
    """
    Compile the prompt and get any additional stop strings from the template.
    Template stop strings can be overriden by sampler overrides if force is true.
    """

    # Locally store tools dict
    tools = data.model_dump()["tools"]

    # Assistant prefill — continue a partial assistant reply instead of starting a
    # new one. BeaverNet's assistant_prefill capability check tries four forms, all
    # ending with a partial assistant message: (1) a plain final assistant message,
    # (2) vLLM continue_final_message:true + add_generation_prompt:false, (3)
    # partial:true on the last message, (4) prefix:true on it. A final assistant
    # message IS a prefill, so all four are handled by continuing it: no fresh
    # generation header, and the template's assistant-turn closer is stripped after
    # rendering so generation appends to the partial content ("…The capital of
    # France is" -> "Paris.", not a restarted sentence).
    _last = data.messages[-1] if data.messages else None
    _last_assistant = _last is not None and _last.role == "assistant"
    if data.continue_final_message and not _last_assistant:
        raise HTTPException(
            400, "continue_final_message requires the last message to have role='assistant'."
        )
    _continue_prefill = bool(_last_assistant or data.continue_final_message)
    if _continue_prefill:
        data.add_generation_prompt = False

    try:
        data.template_vars.update(
            {
                "add_generation_prompt": data.add_generation_prompt,
                "tools": tools,
                "functions": data.functions,
            }
        )
        # Model-specific template-var defaults (e.g. Animus thinking-on:
        # enable_thinking / preserve_thinking). Request-level values already present
        # in data.template_vars win (setdefault); reasoning_effort below may still
        # override enable_thinking.
        for _k, _v in getattr(model.container, "default_template_vars", {}).items():
            data.template_vars.setdefault(_k, _v)
        if data.reasoning_effort is not None:
            # Explicit request-level effort overrides the server-side
            # force_enable_thinking default. Templates that understand effort
            # levels can read reasoning_effort directly; for templates gated on
            # enable_thinking (e.g. Gemma-4), none/minimal turn thinking off and
            # low/medium/high turn it on. Families with their own tier names
            # alias OAI levels (Qwen3.5/3.8: high -> xhigh).
            effort = getattr(model.container, "reasoning_effort_aliases", {}).get(
                data.reasoning_effort, data.reasoning_effort
            )
            data.template_vars["reasoning_effort"] = effort
            data.template_vars["enable_thinking"] = effort not in (
                "none",
                "minimal",
            )
        elif model.container.force_enable_thinking:
            data.template_vars.update({"enable_thinking": True})

        prompt, mm_embeddings, template_vars = await format_messages_with_template(
            data.messages, data.template_vars
        )

        # NOTE: the empty-thought restoration (_muse_restore_empty_thought) was
        # REMOVED 2026-12-30: injecting empty to=self blocks into thought-stripped
        # history taught the model to imitate EMPTY thinking (thinking broke several
        # replies in), and it did not reduce repetition (inn 47% vs 58% = noise).
        # Answer-only history is what the model handles correctly; the helper is kept
        # below for reference but no longer applied. Repetition is mitigated by DRY
        # (default-on, gated out of the thought channel by exl2 470e6a6).

        # Append response prefix if present
        if data.response_prefix:
            if data.add_generation_prompt:
                prompt += data.response_prefix
            else:
                xlogger.warning(
                    "Could not add response prefix because add_generation_prompt is False"
                )

        # Removes the starting BOS token if the model adds one
        # This is to prevent add_bos_token from adding multiple bos tokens
        bos_token = template_vars.get("bos_token")
        if bos_token and model.container.hf_model.add_bos_token() and prompt.startswith(bos_token):
            prompt = prompt.removeprefix(bos_token)

        # Force-inject the reasoning opener so finetunes that do not spontaneously
        # open the thought channel are prefilled into it (e.g. Gemma-4's
        # '<|channel>thought\n'). The template leaves a normal thinking turn at
        # '<|turn>model\n' expecting the model to emit the opener itself; many
        # finetunes never do. Prefilling it forces the reasoning channel, and
        # _start_in_reasoning_mode() below detects the trailing opener so the parser
        # streams the continuation as reasoning_content. Skipped when thinking is
        # disabled or the channel is already open (e.g. after a tool response).
        mc = model.container
        # Muse recipient-channel protocol: the generation prompt ends at
        # '<|start|>assistant' and the MODEL is expected to emit the recipient
        # header (' to=self<|message|>' thought). In practice it frequently does
        # NOT open the thought channel and answers directly (empty
        # reasoning_content) -- triggered by a reply-as response_prefix
        # ('**Narrator**: ') appended at the generation point, and by system-prompt
        # content (e.g. a global top-level system prompt) that nudges it straight to
        # the answer. Force the thought opener on EVERY Muse reasoning generation
        # (narrator on OR off, any system prompt) so thinking always runs; same
        # mechanism as force_thought_block. Gated on add_generation_prompt so a
        # continue/append (no fresh generation prompt) is never force-opened.
        _muse_gen = getattr(mc, "is_muse", False) and bool(data.add_generation_prompt)
        # Never force a thought opener into a prefill continuation -- the prompt
        # ends mid-answer and generation must append content, not open thought.
        # Per-LoRA answer-channel prefill (lora.force_answer_channel). Some tunes write
        # the whole reply INSIDE the thought channel and never open the answer channel,
        # so the user gets reasoning and no reply -- and neither reasoning:false nor
        # enable_thinking:false helps, because the MODEL itself picks the thought
        # recipient. Prefilling the ANSWER recipient instead starts generation in the
        # answer channel, the context those tunes were trained for.
        _answer_ch = getattr(mc, "answer_channel_token", "")
        if (
            getattr(mc, "lora_force_answer_channel", False)
            and _muse_gen
            and _answer_ch
            and not _continue_prefill
        ):
            if not prompt.endswith(_answer_ch):
                prompt += _answer_ch
            return prompt, mm_embeddings

        _force_opener = (mc.force_thought_block or _muse_gen) and not _continue_prefill
        if (
            _force_opener
            and mc.reasoning
            and mc.reasoning_start_token
            and data.template_vars.get("enable_thinking", True)
            and (_muse_gen or not _start_in_reasoning_mode(prompt))
        ):
            opener = mc.reasoning_start_token + (mc.reasoning_suppress_header or "")
            # Idempotent: never double the opener. For Muse force it regardless of
            # _start_in_reasoning_mode (a long restored history can carry a stray
            # recipient marker that makes that heuristic misfire and skip the
            # opener -> thinking disappears at depth). The prefill also sets
            # reasoning_budget_start_open so the budget counts from token 1.
            if not prompt.endswith(opener):
                prompt += opener

        # Assistant prefill: strip the template's assistant-turn closer so the prompt
        # ends at the partial content and generation continues that message (the
        # templates otherwise render a final assistant message as a closed turn).
        if _continue_prefill:
            for closer in getattr(mc, "continuation_closers", []):
                if closer and prompt.endswith(closer):
                    prompt = prompt[: -len(closer)]
                    break

        return prompt, mm_embeddings

    except KeyError as exc:
        error_message = handle_request_error(
            "Could not find a Conversation from prompt template "
            f"'{model.container.prompt_template.name}'. "
            "Check your spelling?",
        ).error.message

        raise HTTPException(400, error_message) from exc
    except TemplateError as exc:
        error_message = handle_request_error(f"TemplateError: {str(exc)}").error.message

        raise HTTPException(400, error_message) from exc


def _parse_tool_calls(
    text: str,
    tool_format: str,
    request_id: str,
) -> list:
    """
    Parse collected tool calls and convert to OAI format.

    Insert tool indices as well. (These are not choice indices; OAI enumerates the tool
    calls within each individual choice for the sake of streaming incomplete tool arg
    deltas, which we don't do here.)
    """

    parsed = parse_toolcalls(text, tool_format)
    for tc_idx, p in enumerate(parsed):
        p.index = tc_idx
    dumped = [p.model_dump(mode="json") for p in parsed]

    if len(parsed):
        xlogger.debug(
            f"Parsed {len(parsed)} tool calls in chat completion request {request_id}",
            details=f"(format={tool_format})",
        )
    return dumped


async def _chat_stream_collector(
    task_idx: int,
    gen_queue: asyncio.Queue | None,
    request_id: str,
    prompt: str,
    params: ChatCompletionRequest,
    start_in_reasoning_mode: bool,
    mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    streaming_mode: bool = True,
    disconnect_handler: DisconnectHandler = None,
):
    """
    Starts a request on the backend and collects generations while tracking phase, for a single
    choice.

    In streaming mode, emits chunks of text to be emitted as deltas to the client, divided into
    reasoning/content/tool phases. Tool calls are parsed together at the end of stream, so the
    last chunk contains all tool calls collected for the turn.

    In non-streaming mode, collects everything with the same logic but then emits a single
    response packet at the end, to be combined with any other choices (for n>1 requests) and
    sent together to the client.
    """

    mc = model.container
    full_reasoning = ""
    full_content = ""
    full_tool = ""

    post_reasoning_whitespace = False
    held_whitespace = ""

    in_reasoning = start_in_reasoning_mode
    in_tool = False

    tool_format = mc.tool_format
    t_tool_start, t_tool_end = get_toolcall_tags(tool_format)
    use_tool = params.tool_choice != "none" and bool(t_tool_start)
    t_tool_start = t_tool_start if use_tool else None
    t_tool_end = t_tool_end if use_tool else None

    # Muse-Glimmer: its reasoning opener " to=self<|message|>" spans multiple tokens, so
    # the generic per-chunk think-tag splitter cannot detect it reliably. A dedicated
    # channel parser routes the whole stream: to=self -> reasoning, to=user/commentary ->
    # content, to=<tool> -> tool call. Disable generic think splitting for Muse.
    is_muse = getattr(mc, "is_muse", False)
    is_animus = getattr(mc, "is_animus", False)
    use_think = mc.reasoning and bool(mc.reasoning_start_token) and not is_muse
    t_think_start = mc.reasoning_start_token if use_think else None
    t_think_end = mc.reasoning_end_token if use_think else None
    t_suppress_header = mc.reasoning_suppress_header if use_think else None
    t_suppress = t_suppress_header

    # A prefill continuation ends inside an already-open channel; seed the parser
    # with that recipient so the bare continuation body is emitted, not dropped as
    # header-less preamble. trailing_open_recipient returns None for a normal prompt.
    muse_parser = (
        MuseChannelParser(start_in_reasoning_mode, trailing_open_recipient(prompt))
        if is_muse else None
    )
    if is_muse:
        in_reasoning = False

    # Regex to identify tool/think tags that may or may not arrive with other text
    splits = [re.escape(s) for s in [t_tool_start, t_tool_end, t_think_start, t_think_end] if s]
    split_re = re.compile("|".join(splits)) if splits else None

    # Collect logprobs
    collected_logprobs = []

    try:
        new_generation = mc.stream_generate(
            request_id,
            prompt,
            params,
            disconnect_handler,
            mm_embeddings,
            filter_trigger=t_think_end if in_reasoning else None,
        )
        generation = {}
        async for generation in new_generation:
            generation["index"] = task_idx
            text = generation.get("text", "")
            finish_reason = generation.get("finish_reason")
            delta_reasoning = ""
            delta_content = ""
            delta_tool = ""
            tag = None

            while text:
                # Find + identify tag and split text into before and after parts
                if split_re:
                    match = split_re.search(text)
                    if match:
                        i, j = match.span()
                        sub, text, tag = text[:i], text[j:], match[0]
                    else:
                        sub, text, tag = text, "", None
                else:
                    sub, text, tag = text, "", None

                # Accumulate text up to tag
                if in_tool:
                    delta_tool += sub
                    full_tool += sub
                elif in_reasoning:
                    if t_suppress:
                        if t_suppress.startswith(sub):
                            t_suppress = t_suppress[len(sub) :]
                            sub = ""
                        elif sub.startswith(t_suppress):
                            sub = sub[len(t_suppress) :]
                            t_suppress = ""
                    delta_reasoning += sub
                    full_reasoning += sub
                else:
                    if post_reasoning_whitespace:
                        if not sub.strip():
                            held_whitespace += sub
                            sub = ""
                        else:
                            # Animus emits TWO structural newlines after the think
                            # closer; the chat template owns that boundary (it trims
                            # content and re-adds "\n\n" when rendering history).
                            # Carrying the held whitespace into content too doubles
                            # the boundary and drifts paragraph spacing, so drop it
                            # and start the reply clean at the first sentence. Other
                            # families keep the hold-and-flush behavior unchanged.
                            if not is_animus:
                                sub = held_whitespace + sub
                            held_whitespace = ""
                            post_reasoning_whitespace = False
                    if muse_parser is not None:
                        # Route Muse channels: self -> reasoning, user/commentary ->
                        # content, tool -> tool call.
                        m_reason, m_content, m_tool = muse_parser.feed(sub)
                        delta_reasoning += m_reason
                        full_reasoning += m_reason
                        delta_content += m_content
                        full_content += m_content
                        delta_tool += m_tool
                        full_tool += m_tool
                    else:
                        delta_content += sub
                        full_content += sub

                # Track output phase. No nesting is expected, except tools may occur in
                # reasoning content
                if tag:
                    if tag == t_tool_end:  # include outer tool tags in output
                        delta_tool += tag
                        full_tool += tag
                    if not in_tool:
                        if tag == t_think_start:
                            post_reasoning_whitespace = False
                            in_reasoning = True
                            t_suppress = t_suppress_header
                        elif tag == t_think_end:
                            post_reasoning_whitespace = True
                            in_reasoning = False
                    if tag == t_tool_start:
                        in_tool = True
                        delta_tool += tag  # include outer tool tags in output
                        full_tool += tag
                    elif tag == t_tool_end:
                        in_tool = False

            # End of stream: flush any buffered Muse channel body so the final answer
            # (and any trailing tool channel) is emitted before the finish chunk.
            if finish_reason and muse_parser is not None:
                m_reason, m_content, m_tool = muse_parser.flush()
                delta_reasoning += m_reason
                full_reasoning += m_reason
                delta_content += m_content
                full_content += m_content
                delta_tool += m_tool
                full_tool += m_tool

            # Collect logprobs for every generated token (reasoning, tool and
            # content spans alike) — logprobs:true must return the distribution
            # for the tokens actually generated, not only the content span.
            # Skip only the boundary chunk that just closed a think/tool tag.
            if "logprobs_content" in generation and tag not in [t_think_end, t_tool_end]:
                collected_logprobs += generation["logprobs_content"]

            # Add the output and emit
            if streaming_mode:
                if len(collected_logprobs):
                    generation["logprob_response"] = ChatCompletionLogprobs(
                        content=collected_logprobs
                    )
                    collected_logprobs = []
                generation["delta_reasoning_content"] = delta_reasoning
                generation["delta_content"] = delta_content
                generation["delta_tool_calls"] = ""
                # Live tool-call progress: the raw tool-phase text streams as it
                # generates so clients can show a "preparing tool call" card on
                # long writes instead of a silent multi-minute stall.
                generation["delta_tool_text"] = delta_tool
                if finish_reason and full_tool:
                    parsed_tools = _parse_tool_calls(full_tool, tool_format, request_id)
                    generation["delta_tool_calls"] = parsed_tools
                    # Only claim a tool_calls turn when calls actually parsed —
                    # a truncated tool body must keep its length/stop finish so
                    # the client can surface the token-limit failure.
                    if parsed_tools:
                        generation["finish_reason"] = "tool_calls"
                await gen_queue.put(generation)

            # End
            if finish_reason:
                break

        # In non-streaming mode, return everything as a single result
        if not streaming_mode:
            has_content = bool(full_content.strip())
            if len(collected_logprobs):
                generation["logprob_response"] = ChatCompletionLogprobs(content=collected_logprobs)
            generation["reasoning_content"] = full_reasoning
            generation["content"] = full_content if has_content else None
            generation["tool_calls"] = _parse_tool_calls(full_tool, tool_format, request_id)
            if generation["tool_calls"]:
                generation["finish_reason"] = "tool_calls"
            return generation

    except Exception as e:
        # Failed before the job enqueued -> free its admission reservation
        # (after enqueue it was already consumed -> no-op).
        fork_gen = getattr(mc, "generator", None)
        if fork_gen is not None and hasattr(fork_gen, "release_reservation"):
            fork_gen.release_reservation(str(request_id).rsplit("-", 1)[0])
        if gen_queue:
            await gen_queue.put(e)
        else:
            return e


async def stream_generate_chat_completion(
    prompt: str,
    embeddings: MultimodalEmbeddingWrapper,
    data: ChatCompletionRequest,
    request: Request,
    model_path: pathlib.Path,
    disconnect_handler: DisconnectHandler,
):
    """
    Generator for the generation process.
    """

    gen_queue = asyncio.Queue()
    gen_tasks: List[asyncio.Task] = []
    return_usage = data.stream_options and data.stream_options.include_usage

    try:
        xlogger.debug(f"Received chat completion streaming request {request.state.id}")

        # Determine if we're streaming content or reasoning_content to start with
        start_in_reasoning_mode = model.container.reasoning and _start_in_reasoning_mode(prompt)

        # For aggregating usage
        usage_stats_list = []

        # Create a stream collector for each choice
        remaining_n = data.n
        for idx in range(0, data.n):
            task_gen_params = data.model_copy(deep=True)
            request_id = _parse_gen_request_id(data.n, request.state.id, idx)
            gen_task = asyncio.create_task(
                _chat_stream_collector(
                    idx,
                    gen_queue,
                    request_id,
                    prompt,
                    task_gen_params,
                    start_in_reasoning_mode,
                    mm_embeddings=embeddings,
                    streaming_mode=True,
                    disconnect_handler=disconnect_handler,
                )
            )
            gen_tasks.append(gen_task)

        # Consumer loop
        while True:
            generation = await gen_queue.get()

            # Stream collector will push an exception to the queue if it fails
            if isinstance(generation, Exception):
                raise generation

            # Create and serialize chunk
            chunk, _, finish_reason, is_empty = _compose_serialize_stream_chunk(
                request.state.id,
                generation,
                model_path.name,
                return_usage and remaining_n == 1,
            )
            if not is_empty:
                yield chunk

            # Send usage chunk on completing last choice
            if finish_reason:
                remaining_n -= 1
                if return_usage:
                    usage_stats_list.append(get_usage_stats(generation))
                    if remaining_n == 0:
                        usage_chunk, usage_chunk_dict = _compose_serialize_stream_usage_chunk(
                            request.state.id,
                            aggregate_usage_stats(usage_stats_list),
                            generation["index"],
                            finish_reason,
                            model_path.name,
                        )
                        yield usage_chunk
                        xlogger.debug(
                            f"Sent UsageStats for request {request.state.id}",
                            usage_chunk_dict,
                        )

            # Check if all tasks are completed
            if all(task.done() for task in gen_tasks) and gen_queue.empty():
                xlogger.debug(f"Finished chat completion streaming request {request.state.id}")
                yield "[DONE]"
                break

    except CancelledError:
        raise

    except ContextLengthExceededError as exc:
        yield get_context_length_generator_error(str(exc))
        # Every SSE stream terminates with data: [DONE], error streams included.
        yield "[DONE]"

    except FullReprocessExceededError as exc:
        yield get_full_reprocess_generator_error(str(exc))
        yield "[DONE]"

    except GrammarTooComplexError as exc:
        yield get_grammar_generator_error(str(exc))
        yield "[DONE]"

    except KeyLimitExceededError as exc:
        yield get_key_limit_generator_error(str(exc))
        yield "[DONE]"

    except Exception as e:
        xlogger.error("Error during chat completion", str(e), details=f"\n{str(e)}")
        yield get_generator_error("Chat completion aborted. Please check the server console.")
        yield "[DONE]"

    finally:
        await disconnect_handler.cleanup()


async def generate_chat_completion(
    prompt: str,
    embeddings: MultimodalEmbeddingWrapper,
    data: ChatCompletionRequest,
    request: Request,
    model_path: pathlib.Path,
    disconnect_handler: DisconnectHandler,
):
    gen_tasks: List[asyncio.Task] = []
    # Non-streaming replies always report usage (OAI spec); streaming is
    # gated on stream_options.include_usage in the streaming entry point.
    return_usage = True

    try:
        xlogger.debug(f"Received chat completion request {request.state.id}")

        # Determine if we're generating content or reasoning_content to start with
        start_in_reasoning_mode = model.container.reasoning and _start_in_reasoning_mode(prompt)

        # Create a stream collector for each choice
        for idx in range(0, data.n):
            task_gen_params = data.model_copy(deep=True)
            request_id = _parse_gen_request_id(data.n, request.state.id, idx)
            gen_task = asyncio.create_task(
                _chat_stream_collector(
                    idx,
                    None,
                    request_id,
                    prompt,
                    task_gen_params,
                    start_in_reasoning_mode,
                    mm_embeddings=embeddings,
                    streaming_mode=False,
                    disconnect_handler=disconnect_handler,
                )
            )
            gen_tasks.append(gen_task)

        await asyncio.wait([*gen_tasks])

        # Create response
        generations = []
        for task in gen_tasks:
            r = task.result()
            if isinstance(r, Exception):
                raise r
            generations.append(r)
        response = _compose_response(request.state.id, generations, model_path.name, return_usage)

        xlogger.debug(f"Finished chat completion request {request.state.id}")
        return response

    except CancelledError:
        raise

    except ContextLengthExceededError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise ContextLengthHTTPException(error_message) from exc

    except FullReprocessExceededError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise FullReprocessHTTPException(error_message) from exc

    except GrammarTooComplexError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise GrammarHTTPException(error_message) from exc

    except KeyLimitExceededError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise KeyLimitHTTPException(error_message) from exc

    except Exception as exc:
        error_message = handle_request_error(
            f"Chat completion {request.state.id} aborted. Maybe the model was unloaded? "
            "Please check the server console."
        ).error.message

        # Server error if there's a generation exception
        raise HTTPException(503, error_message) from exc

    finally:
        await disconnect_handler.cleanup()
