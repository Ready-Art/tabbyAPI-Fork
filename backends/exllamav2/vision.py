"""Vision utilities for ExLlamaV2."""

from async_lru import alru_cache

from common import model
from common.optional_dependencies import dependencies
from common.image_util import get_image

# Since this is used outside the Exl2 backend, the dependency
# may be optional
if dependencies.exllamav2:
    from exllamav2.generator import ExLlamaV2MMEmbedding


# Fetch the return type on runtime
@alru_cache(20)
async def get_image_embedding_exl2(url: str) -> "ExLlamaV2MMEmbedding":
    image = await get_image(url)
    return model.container.vision_model.get_image_embeddings(
        model=model.container.model,
        tokenizer=model.container.tokenizer,
        image=image,
        text_alias=None,
    )


@alru_cache(64)
async def get_image_embedding_fork(url: str, max_soft_tokens: int = 0) -> "ExLlamaV2MMEmbedding":
    """Native Gemma-4 vision tower (mmproj) -> soft-token MMEmbedding. The boi/eoi
    tokens are emitted as normal special-token text around the alias (see the
    multimodal wrapper), so only the N soft tokens are indexed embeddings -- no
    cross-rank embedding lookup is needed on the master."""
    image = await get_image(url)
    vc = model.vision_container
    result = (await vc.embed_images([image], max_soft_tokens or None))[0]
    return ExLlamaV2MMEmbedding(
        model=model.container.model,
        embeddings=result["embeddings"],
        text_alias=None,
    )


def clear_image_embedding_cache():
    get_image_embedding_exl2.cache_clear()
    get_image_embedding_fork.cache_clear()
