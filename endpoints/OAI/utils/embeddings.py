"""
This file is derived from
[text-generation-webui openai extension embeddings](https://github.com/oobabooga/text-generation-webui/blob/1a7c027386f43b84f3ca3b0ff04ca48d861c2d7a/extensions/openai/embeddings.py)
and modified.
The changes introduced are: Suppression of progress bar,
typing/pydantic classes moved into this file,
embeddings function declared async.
"""

import base64
from fastapi import Request
import numpy as np
from common.logger import xlogger

from common import model
from endpoints.OAI.types.embedding import (
    EmbeddingObject,
    EmbeddingsRequest,
    EmbeddingsResponse,
    UsageInfo,
)


def float_list_to_base64(float_array: np.ndarray) -> str:
    """
    Converts the provided list to a float32 array for OpenAI
    Ex. float_array = np.array(float_list, dtype="float32")
    """

    # Encode raw bytes into base64
    encoded_bytes = base64.b64encode(float_array.tobytes())

    # Turn raw base64 encoded bytes into ASCII
    ascii_string = encoded_bytes.decode("ascii")
    return ascii_string


async def get_embeddings(data: EmbeddingsRequest, request: Request) -> dict:
    model_path = model.embeddings_container.model_dir

    xlogger.debug(f"Received embeddings request {request.state.id}")

    if not isinstance(data.input, list):
        data.input = [data.input]

    from backends.embedding.model import EmbeddingGemmaContainer
    from common.embedding_limiter import embedding_slot

    try:
        # Per-key + server-wide in-flight caps; over-cap -> 429 + Retry-After.
        # The slot is released on errors and client disconnects alike.
        async with embedding_slot():
            if isinstance(model.embeddings_container, EmbeddingGemmaContainer):
                embedding_data = await model.embeddings_container.generate(
                    data.input,
                    dimensions=getattr(data, "dimensions", None),
                    prompt_name=getattr(data, "prompt_name", None),
                )
            else:
                embedding_data = await model.embeddings_container.generate(data.input)
    except ValueError as exc:
        from fastapi import HTTPException

        raise HTTPException(400, str(exc)) from exc

    # OAI expects a return of base64 if the input is base64
    embedding_object = [
        EmbeddingObject(
            embedding=float_list_to_base64(emb)
            if data.encoding_format == "base64"
            else emb.tolist(),
            index=n,
        )
        for n, emb in enumerate(embedding_data.get("embeddings"))
    ]

    usage = embedding_data.get("usage")
    response = EmbeddingsResponse(
        data=embedding_object,
        model=model_path.name,
        usage=UsageInfo(prompt_tokens=usage, total_tokens=usage),
    )

    # Aggregated per-user usage summary (one INFO line per interval) instead
    # of per-request spam. The user identifier comes from the API key.
    from common.auth import current_user_id
    from common.embedding_stats import record_embedding_request

    record_embedding_request(current_user_id.get(), len(data.input), usage or 0)

    xlogger.debug(f"Finished embeddings request {request.state.id}")

    return response
