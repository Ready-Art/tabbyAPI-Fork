"""
Manages the storage and utility of model containers.

Containers exist as a common interface for backends.
"""

import aiofiles
import pathlib
from enum import Enum
from fastapi import HTTPException
from common.logger import xlogger
from ruamel.yaml import YAML
from typing import Dict, Optional

from backends.base_model_container import BaseModelContainer
from backends.embedding.model import EmbeddingGemmaContainer
from backends.rerank.model import RerankContainer
from backends.vision.model import Gemma4VisionContainer
from backends.vision.muse_model import MuseVisionContainer
from backends.vision.nemochonk_model import NemoVisionContainer
from common.errors import ContextLengthExceededError, ContextLengthHTTPException
from common.logger import get_loading_progress_bar
from common.multimodal import MultimodalEmbeddingWrapper
from common.networking import handle_request_error
from common.sampling import BaseSamplerRequest
from common.tabby_config import config
from common.optional_dependencies import dependencies
from common.transformers_utils import HFModel
from common.utils import deep_merge_dict, unwrap

# Global variables for model container
container: Optional[BaseModelContainer] = None
embeddings_container = None
rerank_container = None
vision_container = None


_BACKEND_REGISTRY: Dict[str, BaseModelContainer] = {}

if dependencies.exllamav2:
    from backends.exllamav2.model import ExllamaV2Container

    _BACKEND_REGISTRY["exllamav2"] = ExllamaV2Container


if dependencies.exllamav3:
    from backends.exllamav3.model import ExllamaV3Container

    _BACKEND_REGISTRY["exllamav3"] = ExllamaV3Container


if dependencies.extras:
    from backends.infinity.model import InfinityContainer


class ModelType(Enum):
    MODEL = "model"
    DRAFT = "draft"
    EMBEDDING = "embedding"
    VISION = "vision"


def load_progress(module, modules):
    """Wrapper callback for load progress."""
    yield module, modules


def detect_backend(hf_model: HFModel) -> str:
    """Determine the appropriate backend based on model files and configuration."""

    quant_method = hf_model.quant_method()

    if quant_method == "exl3":
        return "exllamav3"
    else:
        return "exllamav2"


async def apply_load_defaults(model_path: pathlib.Path, **kwargs):
    """
    Applies model load overrides.
    Sources are from inline config and use_as_default.
    Currently agnostic due to different schemas for API and config.
    """

    override_config_path = model_path / "tabby_config.yml"

    # Initialize overrides dict
    overrides = {"draft_model": {}}
    model_inline_config = None

    if override_config_path.exists():
        async with aiofiles.open(
            override_config_path, "r", encoding="utf8"
        ) as override_config_file:
            contents = await override_config_file.read()

            # Create a temporary YAML parser
            yaml = YAML(typ="safe")
            inline_config = unwrap(yaml.load(contents), {})

            # Check for inline model overrides and merge config defaults
            model_inline_config = unwrap(inline_config.get("model"), {})
            if model_inline_config:
                overrides = {**overrides, **model_inline_config}
            else:
                xlogger.warning(
                    "Cannot find inline model overrides. "
                    'Make sure they are nested under a "model:" key'
                )

            # Merge draft overrides beforehand and merge config defaults
            draft_inline_config = unwrap(inline_config.get("draft_model"), {})
            if draft_inline_config:
                overrides["draft_model"] = {
                    **overrides.get("draft_model"),
                    **draft_inline_config,
                }

    # Add use_as_default
    overrides = {**overrides, **config.model_defaults}
    overrides["draft_model"] = {
        **overrides.get("draft_model"),
        **config.draft_model_defaults,
    }

    # Merge the override and model kwargs
    # No need to preserve the original overrides dict
    merged_kwargs = deep_merge_dict(overrides, kwargs)

    xlogger.debug(
        "Applying load defaults",
        {
            "kwargs": kwargs,
            "model_inline_config": model_inline_config,
            "overrides": overrides,
            "merged_kwargs": merged_kwargs,
        },
    )
    return merged_kwargs


async def unload_model(skip_wait: bool = False, shutdown: bool = False):
    """Unloads a model"""
    global container

    await container.unload(skip_wait=skip_wait, shutdown=shutdown)
    container = None


async def load_model_gen(model_path: pathlib.Path, **kwargs):
    """Generator to load a model"""
    global container

    # Check if the model is already loaded
    if container and container.model:
        loaded_model_name = container.model_dir.name

        if loaded_model_name == model_path.name and container.loaded:
            xlogger.info(f'Model "{loaded_model_name}" is already loaded')
            return

        if container.loaded:
            xlogger.info("Unloading existing model.")
            await unload_model()

    # Reset to prepare for a new container
    container = None

    # Model_dir is already provided
    if "model_dir" in kwargs:
        kwargs.pop("model_dir")

    # Merge with config and inline defaults
    # TODO: Figure out a way to do this with Pydantic validation
    # and ModelLoadRequest. Pydantic doesn't have async validators
    kwargs = await apply_load_defaults(model_path, **kwargs)

    # Fetch the extra HF configuration options
    hf_model = await HFModel.from_directory(model_path)

    # Override the max sequence length based on user
    max_seq_len = kwargs.get("max_seq_len")
    if max_seq_len == -1:
        kwargs["max_seq_len"] = hf_model.hf_config.get_max_position_embeddings()

    # Create a new container and check if the right dependencies are installed
    backend = unwrap(kwargs.get("backend"), detect_backend(hf_model))
    container_class = _BACKEND_REGISTRY.get(backend)

    if not container_class:
        available_backends = list(_BACKEND_REGISTRY.keys())
        if backend in {"exllamav2", "exllamav3"}:
            raise ValueError(
                f"Backend '{backend}' selected, but required dependencies are not installed."
            )
        else:
            raise ValueError(
                f"Invalid backend '{backend}'. Available backends: {available_backends}"
            )

    xlogger.info(f"Using backend {backend}")
    new_container: BaseModelContainer = await container_class.create(
        model_path.resolve(), hf_model, **kwargs
    )

    # Add possible types of models that can be loaded
    model_type = [ModelType.MODEL]

    if new_container.use_draft_model:
        model_type.insert(0, ModelType.DRAFT)

    if new_container.use_vision:
        model_type.insert(0, ModelType.VISION)

    load_status = new_container.load_gen(load_progress, **kwargs)

    progress = get_loading_progress_bar()
    progress.start()

    try:
        index = 0
        async for module, modules in load_status:
            current_model_type = model_type[index].value
            if module == 0:
                loading_task = progress.add_task(
                    f"[cyan]Loading {current_model_type} modules", total=modules
                )
            else:
                progress.advance(loading_task)

            yield module, modules, current_model_type

            if module == modules:
                # Switch to model progress if the draft model is loaded
                if index == len(model_type):
                    progress.stop()
                else:
                    index += 1

        container = new_container
    finally:
        progress.stop()


async def load_model(model_path: pathlib.Path, **kwargs):
    async for _ in load_model_gen(model_path, **kwargs):
        pass


async def load_loras(lora_dir, **kwargs):
    """Wrapper to load loras."""
    if len(container.get_loras()) > 0:
        await unload_loras()

    return await container.load_loras(lora_dir, **kwargs)


async def unload_loras():
    """Wrapper to unload loras"""
    await container.unload(loras_only=True)


async def requantize_layers(spec: dict):
    """Wrapper for per-layer on-demand weight requantization (hot swap)."""
    return await container.requantize_layers(spec)


async def load_embedding_model(model_path: pathlib.Path, **kwargs):
    global embeddings_container

    # Fail fast on a bad path: without this, transformers treats a nonexistent
    # local dir as a HF repo ID and hangs on hub resolution (404 HEAD + retries).
    model_path = pathlib.Path(model_path).resolve()
    if not model_path.is_dir():
        raise ValueError(
            f"Embedding model directory not found: {model_path}. "
            "Check embeddings.embedding_model_dir and embedding_model_name "
            "in config.yml (the dir is resolved relative to the server's "
            "working directory unless absolute)."
        )

    # Backend routing: "auto" picks the native CPU-first backend for
    # embedding_gemma2 models (no extras required); anything else goes to
    # infinity-emb as before.
    backend = unwrap(kwargs.get("embedding_backend"), "auto")
    model_type = None
    cfg_path = model_path / "config.json"
    if cfg_path.exists():
        import json

        model_type = json.loads(cfg_path.read_text()).get("model_type")
    if backend == "auto":
        backend = "native" if model_type == "embedding_gemma2" else "infinity"

    if backend == "native":
        if model_type != "embedding_gemma2":
            raise ValueError(
                f"The native embedding backend supports embedding_gemma2 models only "
                f"(got '{model_type}'). Use embedding_backend: infinity for other models."
            )
    elif backend == "infinity":
        if not dependencies.extras:
            raise ImportError(
                "Skipping embeddings because infinity-emb is not installed.\n"
                "Please run the following command in your environment "
                "to install extra packages:\n"
                "pip install -U .[extras]"
            )
    else:
        raise ValueError(f"Unknown embedding_backend '{backend}' (auto/native/infinity).")

    # Check if the model is already loaded
    if embeddings_container and getattr(embeddings_container, "loaded", False):
        loaded_model_name = embeddings_container.model_dir.name

        if loaded_model_name == model_path.name:
            raise ValueError(f'Embeddings model "{loaded_model_name}" is already loaded! Aborting.')

        xlogger.info("Unloading existing embeddings model.")
        await unload_embedding_model()

    # Reset to prepare for a new container
    embeddings_container = None

    if backend == "native":
        new_embeddings_container = EmbeddingGemmaContainer(model_path)
    else:
        new_embeddings_container = InfinityContainer(model_path)
    await new_embeddings_container.load(**kwargs)

    embeddings_container = new_embeddings_container


async def unload_embedding_model():
    global embeddings_container

    await embeddings_container.unload()
    embeddings_container = None


async def load_rerank_model(model_path: pathlib.Path, **kwargs):
    global rerank_container

    # Fail fast on a bad path (same contract as load_embedding_model: without
    # this, transformers treats a nonexistent local dir as a HF repo ID and
    # hangs on hub resolution).
    model_path = pathlib.Path(model_path).resolve()
    if not model_path.is_dir():
        raise ValueError(
            f"Rerank model directory not found: {model_path}. "
            "Check rerank.rerank_model_dir and rerank_model_name "
            "in config.yml (the dir is resolved relative to the server's "
            "working directory unless absolute)."
        )

    cfg_path = model_path / "config.json"
    model_type = None
    if cfg_path.exists():
        import json

        model_type = json.loads(cfg_path.read_text()).get("model_type")
    if model_type != "deberta-v2":
        raise ValueError(
            f"The native rerank backend supports deberta-v2 models only "
            f"(got '{model_type}')."
        )

    if rerank_container and getattr(rerank_container, "loaded", False):
        loaded_model_name = rerank_container.model_dir.name

        if loaded_model_name == model_path.name:
            raise ValueError(f'Rerank model "{loaded_model_name}" is already loaded! Aborting.')

        xlogger.info("Unloading existing rerank model.")
        await unload_rerank_model()

    rerank_container = None

    new_rerank_container = RerankContainer(model_path)
    await new_rerank_container.load(**kwargs)

    rerank_container = new_rerank_container


async def unload_rerank_model():
    global rerank_container

    await rerank_container.unload()
    rerank_container = None


async def load_vision_model(model_path: pathlib.Path, **kwargs):
    global vision_container

    # Fail fast on a bad path (same contract as load_embedding_model).
    model_path = pathlib.Path(model_path).resolve()
    if not model_path.is_dir():
        raise ValueError(
            f"Vision mmproj directory not found: {model_path}. "
            "Check vision.vision_model_dir and vision_model_name in config.yml "
            "(build the mmproj with backends/vision/convert_mmproj.py)."
        )
    if not (model_path / "mmproj.safetensors").exists():
        raise ValueError(
            f"{model_path} has no mmproj.safetensors -- not a vision mmproj artifact."
        )

    if vision_container and getattr(vision_container, "loaded", False):
        loaded_model_name = vision_container.model_dir.name
        if loaded_model_name == model_path.name:
            raise ValueError(f'Vision model "{loaded_model_name}" is already loaded! Aborting.')
        xlogger.info("Unloading existing vision model.")
        await unload_vision_model()

    vision_container = None
    # Dispatch on the mmproj artifact type: Muse-Glimmer towers are
    # CPU-only (muse_model); everything else is the Gemma-4 tower.
    _kind = "gemma4"
    try:
        import json as _json
        _kind = _json.loads((model_path / "mmproj_config.json").read_text()).get(
            "model_type", "gemma4")
    except Exception:
        pass
    if _kind == "muse_glimmer_vision_mmproj":
        new_vision_container = MuseVisionContainer(model_path)
    elif _kind == "nemochonk_vision_mmproj":
        new_vision_container = NemoVisionContainer(model_path)
    else:
        new_vision_container = Gemma4VisionContainer(model_path)
    await new_vision_container.load(**kwargs)
    vision_container = new_vision_container


async def unload_vision_model():
    global vision_container

    if vision_container is not None:
        vision_container.unload()
    vision_container = None


async def check_vision_container():
    """FastAPI depends that checks if a vision model is loaded."""
    if vision_container is None:
        error_message = handle_request_error(
            "No vision models are currently loaded.",
            exc_info=False,
        ).error.message
        raise HTTPException(503, error_message)


async def check_model_container():
    """FastAPI depends that checks if a model isn't loaded or currently loading."""

    if container is None:
        error_message = handle_request_error(
            "No models are currently loaded.",
            exc_info=False,
        ).error.message

        raise HTTPException(503, error_message)


async def check_embeddings_container():
    """
    FastAPI depends that checks if an embeddings model is loaded.

    This is the same as the model container check, but with embeddings instead.
    """

    if embeddings_container is None:
        error_message = handle_request_error(
            "No embedding models are currently loaded.",
            exc_info=False,
        ).error.message

        raise HTTPException(503, error_message)


async def check_rerank_container():
    """FastAPI depends that checks if a rerank model is loaded."""

    if rerank_container is None:
        error_message = handle_request_error(
            "No rerank models are currently loaded.",
            exc_info=False,
        ).error.message

        raise HTTPException(503, error_message)


def check_context_length(
    prompts: str | list[str],
    params: BaseSamplerRequest,
    mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
):
    """Reject oversized prompts before a streaming response commits HTTP 200."""

    if isinstance(prompts, str):
        prompts = [prompts]

    try:
        for prompt in prompts:
            container.validate_context_length(prompt, params, mm_embeddings)
    except ContextLengthExceededError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise ContextLengthHTTPException(error_message) from exc
