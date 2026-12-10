from typing import List, Optional

from pydantic import BaseModel, Field


class RerankRequest(BaseModel):
    """Jina/Cohere/infinity-compatible rerank request."""

    model: Optional[str] = Field(
        None,
        description="Name of the rerank model to use. "
        "If not provided, the default model will be used.",
    )
    query: str = Field(..., description="The query to rerank documents against.")
    documents: List[str] = Field(
        ..., description="The candidate documents to score against the query."
    )
    top_n: Optional[int] = Field(
        None,
        description="Return only the top N results (default: all, sorted by "
        "descending relevance).",
    )
    return_documents: bool = Field(
        False,
        description="Include the document text in each result (default: False).",
    )


class RerankResult(BaseModel):
    index: int = Field(..., description="Index of the document in the request's documents list.")
    relevance_score: float = Field(..., description="Raw relevance logit (higher = more relevant).")
    document: Optional[str] = Field(
        None, description="The document text (only when return_documents is true)."
    )


class RerankUsage(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0


class RerankResponse(BaseModel):
    id: str = Field(..., description="Request ID.")
    model: str = Field(..., description="Name of the rerank model used.")
    results: List[RerankResult] = Field(
        ..., description="Results sorted by descending relevance_score."
    )
    usage: RerankUsage = Field(..., description="Token usage across all query+document pairs.")
