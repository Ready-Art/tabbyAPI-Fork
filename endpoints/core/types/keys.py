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


class KeyInfo(BaseModel):
    key: str
    user: str
    banned: bool
    allow_embeddings: bool = False
    allow_rerank: bool = False
    allow_vision: bool = False


class KeyListResponse(BaseModel):
    keys: List[KeyInfo]


class KeyAddResponse(BaseModel):
    key: str
    user: str


class KeyOpResponse(BaseModel):
    success: bool
    detail: str = ""
