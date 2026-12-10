from backends.exllamav2.vision import get_image_embedding_exl2, get_image_embedding_fork
from backends.exllamav3.vision import get_image_embedding_exl3
from common import model
from common.logger import xlogger
from pydantic import BaseModel, Field
from typing import List

from common.optional_dependencies import dependencies

if dependencies.exllamav2:
    from exllamav2 import ExLlamaV2VisionTower
if dependencies.exllamav3:
    from exllamav3 import Model


class MultimodalEmbeddingWrapper(BaseModel):
    """Common multimodal embedding wrapper"""

    type: str = None
    content: list = Field(default_factory=list)
    text_alias: List[str] = Field(default_factory=list)

    async def add(self, url: str, max_soft_tokens: int = 0):
        # Determine the type of vision embedding to use
        if not self.type:
            if getattr(model, "vision_container", None) is not None:
                self.type = "Gemma4VisionFork"
            elif dependencies.exllamav2 and isinstance(
                model.container.vision_model, ExLlamaV2VisionTower
            ):
                self.type = "ExLlamaV2MMEmbedding"
            elif dependencies.exllamav3 and isinstance(model.container.vision_model, Model):
                self.type = "MMEmbedding"

        # Create the embedding
        if self.type == "Gemma4VisionFork":
            embedding = await get_image_embedding_fork(url, max_soft_tokens)
            self.content.append(embedding)
            # Wrap the soft-token alias in the boi/eoi special tokens as TEXT: they
            # tokenize normally (sqrt(hidden) scaled by the text embedding module),
            # while the alias expands to the indexed soft-token ids. Avoids a
            # cross-rank embedding lookup on the TP master.
            tok = model.container.tokenizer
            pieces = tok.get_id_to_piece_list(True)
            vc = model.vision_container
            boi = pieces[vc.boi_token_id] if vc.boi_token_id is not None else ""
            eoi = pieces[vc.eoi_token_id] if vc.eoi_token_id is not None else ""
            self.text_alias.append(f"{boi}{embedding.text_alias}{eoi}")
        elif self.type == "ExLlamaV2MMEmbedding":
            embedding = await get_image_embedding_exl2(url)
            self.content.append(embedding)
            self.text_alias.append(embedding.text_alias)
        elif self.type == "MMEmbedding":
            embedding = await get_image_embedding_exl3(url)
            self.content.append(embedding)
            self.text_alias.append(embedding.text_alias)
        else:
            xlogger.error("No valid vision model to create embedding")