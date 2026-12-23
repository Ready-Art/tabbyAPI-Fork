from pydantic import AliasChoices, BaseModel, Field, field_validator
from time import time
from typing import Literal, Union, List, Optional, Dict
from uuid import uuid4

from endpoints.OAI.types.common import UsageStats, CommonCompletionRequest
from endpoints.OAI.types.tools import NamedToolChoice, ToolSpec, ToolCall


class ChatCompletionLogprobLeaf(BaseModel):
    token: str
    token_id: Optional[int] = None  # not standard but widely adopted
    logprob: float


class ChatCompletionLogprob(BaseModel):
    token: str
    token_id: Optional[int] = None  # not standard but widely adopted
    logprob: float
    top_logprobs: Optional[List[ChatCompletionLogprobLeaf]] = Field(default_factory=list)


class ChatCompletionLogprobs(BaseModel):
    content: List[ChatCompletionLogprob] = Field(default_factory=list)


class ChatCompletionImageUrl(BaseModel):
    url: str
    detail: Optional[str] = None


class ChatCompletionMessagePart(BaseModel):
    # video/audio variants are accepted by the schema only so they can be rejected
    # with a clear 400 (vision is image-only); see format_messages_with_template.
    type: Literal[
        "text", "image_url", "video", "video_url", "audio", "input_audio", "audio_url"
    ] = "text"
    text: Optional[str] = None
    image_url: Optional[ChatCompletionImageUrl] = None
    video: Optional[dict] = None
    video_url: Optional[dict] = None
    audio: Optional[dict] = None
    input_audio: Optional[dict] = None
    audio_url: Optional[dict] = None


class ChatCompletionMessage(BaseModel):
    role: str = "user"
    content: Optional[Union[str, List[ChatCompletionMessagePart]]] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRespChoice(BaseModel):
    # Index is 0 since we aren't using multiple choices
    index: int = 0
    finish_reason: Optional[str] = None
    eos_reason: Optional[str] = None

    # Lets us understand why it stopped and if we need to generate a tool_call
    stop_str: Optional[str] = None
    message: ChatCompletionMessage
    logprobs: Optional[ChatCompletionLogprobs] = None


class ChatCompletionStreamChoice(BaseModel):
    # Index is 0 since we aren't using multiple choices
    index: int = 0
    finish_reason: Optional[str] = None
    eos_reason: Optional[str] = None
    delta: Union[ChatCompletionMessage, dict] = {}
    logprobs: Optional[ChatCompletionLogprobs] = None


# Inherited from common request
class ChatCompletionRequest(CommonCompletionRequest):
    # Chat-specific sampling defaults (override the BaseSamplerRequest
    # fallbacks for chat completions only; plain completions and Kobold
    # keep the global defaults). Explicit request values always win.
    temperature: Optional[float] = Field(1.0, ge=0, le=10)
    top_k: Optional[int] = Field(64, ge=-1)
    top_p: Optional[float] = Field(0.95, ge=0, le=1)
    min_p: Optional[float] = Field(0.05)
    frequency_penalty: Optional[float] = Field(0.0, ge=0)
    presence_penalty: Optional[float] = Field(0.0, ge=0)

    messages: List[ChatCompletionMessage]
    prompt_template: Optional[str] = None
    add_generation_prompt: Optional[bool] = True
    template_vars: Optional[dict] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("template_vars", "chat_template_kwargs"),
        description="Aliases: chat_template_kwargs",
    )
    response_prefix: Optional[str] = None
    model: Optional[str] = None

    # OAI reasoning effort. Passed to the chat template as `reasoning_effort`
    # and mapped onto `enable_thinking` for templates gated on that switch
    # (e.g. Gemma-4): none/minimal disable thinking, low/medium/high enable it.
    # xhigh is Qwen3.5/3.8's top tier (its template rejects plain "high"; the
    # backend aliases high -> xhigh for that family).
    reasoning_effort: Optional[
        Literal["none", "minimal", "low", "medium", "high", "xhigh"]
    ] = None

    # Reasoning budget (ReadyArt exllamav2 fork). Caps the tokens spent inside the
    # thought channel; on exhaustion the closer tag + reasoning_budget_message are
    # forced into the stream and sampling resumes on the answer. Overrides the
    # model-level config for this request. 0 / unset = use the model config.
    reasoning_budget_tokens: Optional[int] = Field(None, ge=0)
    reasoning_budget_message: Optional[str] = None

    # tools is follows the format OAI schema, functions is more flexible
    # both are available in the chat template.

    tools: Optional[List[ToolSpec]] = None
    functions: Optional[List[Dict]] = None
    tool_choice: Optional[Union[Literal["none", "auto", "required"], NamedToolChoice]] = None
    parallel_tool_calls: Optional[bool] = True

    # Chat completions requests do not have a BOS token preference. Backend
    # respects the tokenization config for the individual model.
    add_bos_token: Optional[bool] = None

    # Accept json_schema as top-level argument
    json_schema: Optional[object] = None

    @field_validator("template_vars", mode="after")
    def normalize_template_vars(cls, v):
        """Clients may send an explicit null; apply_chat_template calls .update()."""
        return {} if v is None else v

    @field_validator("add_bos_token", mode="after")
    def force_bos_token(cls, v):
        """Always disable add_bos_token with chat completions."""
        return None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid4().hex}")
    choices: List[ChatCompletionRespChoice]
    created: int = Field(default_factory=lambda: int(time()))
    model: str
    object: str = "chat.completion"
    usage: Optional[UsageStats] = None


class ChatCompletionStreamChunk(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid4().hex}")
    choices: List[ChatCompletionStreamChoice]
    created: int = Field(default_factory=lambda: int(time()))
    model: str
    object: str = "chat.completion.chunk"
    usage: Optional[UsageStats] = None
