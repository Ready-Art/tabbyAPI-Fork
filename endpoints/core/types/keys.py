from typing import List, Optional

from pydantic import BaseModel, Field


class KeyAddRequest(BaseModel):
    user: str = Field(description="Identifier shown in console request logs (username/org/email)")
    key: Optional[str] = Field(default=None, description="Key token; generated if absent")


class KeyRemoveRequest(BaseModel):
    key: str


class KeyBanRequest(BaseModel):
    key: str
    banned: bool = True


class KeyInfo(BaseModel):
    key: str
    user: str
    banned: bool


class KeyListResponse(BaseModel):
    keys: List[KeyInfo]


class KeyAddResponse(BaseModel):
    key: str
    user: str


class KeyOpResponse(BaseModel):
    success: bool
    detail: str = ""
