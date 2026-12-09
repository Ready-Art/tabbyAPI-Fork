from typing import List, Optional, Union

from pydantic import BaseModel, Field


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens: Optional[int] = 0


class EmbeddingsRequest(BaseModel):
    input: Union[str, List[str]] = Field(
        ..., description="List of input texts to generate embeddings for."
    )
    encoding_format: str = Field(
        "float",
        description="Encoding format for the embeddings. Can be 'float' or 'base64'.",
    )
    model: Optional[str] = Field(
        None,
        description="Name of the embedding model to use. "
        "If not provided, the default model will be used.",
    )
    dimensions: Optional[int] = Field(
        None,
        description="MRL truncation: keep the leading N dims and re-normalize "
        "(EmbeddingGemma-2 supports up to 768; 512/256/128 are the trained targets).",
    )
    prompt_name: Optional[str] = Field(
        None,
        description="Optional EmbeddingGemma task prompt to prepend "
        "(e.g. SearchQuery, Document, SentenceSimilarity; see "
        "config_sentence_transformers.json in the model directory).",
    )


class EmbeddingObject(BaseModel):
    object: str = Field("embedding", description="Type of the object.")
    embedding: Union[List[float], str] = Field(
        ..., description="Embedding values as a list of floats."
    )
    index: int = Field(..., description="Index of the input text corresponding to the embedding.")


class EmbeddingsResponse(BaseModel):
    object: str = Field("list", description="Type of the response object.")
    data: List[EmbeddingObject] = Field(..., description="List of embedding objects.")
    model: str = Field(..., description="Name of the embedding model used.")
    usage: UsageInfo = Field(..., description="Information about token usage.")
