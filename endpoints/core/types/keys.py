from typing import List, Optional

from pydantic import BaseModel, Field


class KeyAddRequest(BaseModel):
    user: str = Field(description="Identifier shown in console request logs (username/org/email)")
    key: Optional[str] = Field(default=None, description="Key token; generated if absent")
    allow_embeddings: bool = Field(
        default=False, description="Allow this key to use /v1/embeddings"
    )
    allow_rerank: bool = Field(
        default=False, description="Allow this key to use /rerank and /v1/rerank"
    )
    allow_vision: bool = Field(
        default=False, description="Allow this key to send images on chat completions"
    )
    allow_tts: bool = Field(
        default=False, description="Allow this key to use the TTS proxy (/v1/audio/speech)"
    )
    allow_comfyui: bool = Field(
        default=False, description="Allow this key to use the ComfyUI proxy (/v1/comfyui/*)"
    )
    allow_mcp: bool = Field(
        default=False, description="Allow this key to use the MCP bridge (/v1/web/mcp/*)"
    )


class KeyRemoveRequest(BaseModel):
    key: str


class KeyBanRequest(BaseModel):
    key: str
    banned: bool = True


class KeyEmbeddingsRequest(BaseModel):
    key: str
    allowed: bool = True


class KeyRerankRequest(BaseModel):
    key: str
    allowed: bool = True


class KeyVisionRequest(BaseModel):
    key: str
    allowed: bool = True


class KeyTtsRequest(BaseModel):
    key: str
    allowed: bool = True


class KeyComfyuiRequest(BaseModel):
    key: str
    allowed: bool = True


class KeyMcpRequest(BaseModel):
    key: str
    allowed: bool = True


class KeyLimitsRequest(BaseModel):
    key: str
    limits: dict = Field(
        description=(
            "Per-key abuse limits. Fields: max_tokens, max_prompt_tokens, "
            "token_budget_per_min, token_budget_per_hour, rate_per_sec, rate_per_min, "
            "rate_per_hour. Integer >= 0 (0 = unlimited); null clears the field "
            "(config limits: default applies). The key's registrant IP is immutable "
            "and cannot be set here."
        )
    )


class KeyInfo(BaseModel):
    key: str
    user: str
    banned: bool
    allow_embeddings: bool = False
    allow_rerank: bool = False
    allow_vision: bool = False
    allow_tts: bool = False
    allow_comfyui: bool = False
    allow_mcp: bool = False
    ip: Optional[str] = None
    max_tokens: Optional[int] = None
    max_prompt_tokens: Optional[int] = None
    token_budget_per_min: Optional[int] = None
    token_budget_per_hour: Optional[int] = None
    rate_per_sec: Optional[int] = None
    rate_per_min: Optional[int] = None
    rate_per_hour: Optional[int] = None


class KeyListResponse(BaseModel):
    keys: List[KeyInfo]


class KeyAddResponse(BaseModel):
    key: str
    user: str


class KeyOpResponse(BaseModel):
    success: bool
    detail: str = ""
