import asyncio
import pathlib
from typing import Optional
from common.multimodal import MultimodalEmbeddingWrapper
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from sse_starlette import EventSourceResponse

from common import model, sampling
from common.auth import (
    check_admin_key, check_api_key, get_key_permission,
    list_user_keys, add_user_key, remove_user_key, set_user_key_banned, reload_auth_keys,
    set_user_key_embeddings, set_user_key_rerank, set_user_key_vision, set_user_key_limits,
    set_user_key_tts, set_user_key_comfyui, set_user_key_mcp, set_user_key_sync_quota,
)
from common.downloader import hf_repo_download
from common.model import check_embeddings_container, check_model_container
from common.networking import handle_request_error, run_with_request_disconnect
from common.tabby_config import config
from common.templating import PromptTemplate, get_all_templates
from common.utils import unwrap
from common.health import HealthManager
from endpoints.OAI.utils.chat_completion import format_messages_with_template
from endpoints.core.types.auth import AuthPermissionResponse
from endpoints.core.types.keys import (
    KeyAddRequest, KeyRemoveRequest, KeyBanRequest, KeyEmbeddingsRequest, KeyRerankRequest,
    KeyVisionRequest, KeyTtsRequest, KeyComfyuiRequest, KeyMcpRequest, KeyLimitsRequest,
    KeySyncQuotaRequest,
    KeySyncClearRequest,
    KeyListResponse, KeyInfo, KeyAddResponse, KeyOpResponse,
)
from endpoints.core.types.download import DownloadRequest, DownloadResponse
from endpoints.core.types.lora import LoraList, LoraLoadRequest, LoraLoadResponse
from endpoints.core.types.model import (
    EmbeddingModelLoadRequest,
    ModelCard,
    ModelDefaultGenerationSettings,
    ModelList,
    ModelLoadRequest,
    ModelLoadResponse,
    ModelPropsResponse,
)
from endpoints.core.types.health import HealthCheckResponse
from endpoints.core.types.sampler_overrides import (
    SamplerOverrideListResponse,
    SamplerOverrideSwitchRequest,
)
from endpoints.core.types.template import TemplateList, TemplateSwitchRequest
from endpoints.core.types.token import (
    TokenDecodeRequest,
    TokenDecodeResponse,
    TokenEncodeRequest,
    TokenEncodeResponse,
)
from endpoints.core.utils.lora import get_active_loras, get_lora_list
from endpoints.core.utils.model import (
    get_current_model,
    get_current_model_list,
    get_dummy_models,
    get_lora_model_cards,
    get_model_list,
    stream_model_load,
)


router = APIRouter()


# Healthcheck endpoint
@router.get("/health")
async def healthcheck(response: Response) -> HealthCheckResponse:
    """Get the current service health status"""
    healthy, issues = await HealthManager.is_service_healthy()

    if not healthy:
        response.status_code = 503

    return HealthCheckResponse(status="healthy" if healthy else "unhealthy", issues=issues)


@router.get("/.well-known/serviceinfo")
async def service_info():
    return JSONResponse(
        content={
            "version": 0.1,
            "software": {
                "name": "TabbyAPI",
                "repository": "https://github.com/theroyallab/tabbyAPI",
                "homepage": "https://github.com/theroyallab/tabbyAPI",
            },
            "api": {
                "openai": {
                    "name": "OpenAI API",
                    "relative_url": "/v1",
                    "documentation": "https://theroyallab.github.io/tabbyAPI",
                    "version": 1,
                },
                "koboldai": {
                    "name": "KoboldAI API",
                    "relative_url": "/api",
                    "documentation": "https://theroyallab.github.io/tabbyAPI",
                    "version": 1,
                },
            },
        }
    )


# Model list endpoint
@router.get("/v1/models", dependencies=[Depends(check_api_key)])
@router.get("/v1/model/list", dependencies=[Depends(check_api_key)])
async def list_models(request: Request) -> ModelList:
    """
    Lists all models in the model directory.

    Requires an admin key to see all models.
    """

    model_dir = config.model.model_dir
    model_path = pathlib.Path(model_dir)

    draft_model_dir = config.draft_model.draft_model_dir

    if get_key_permission(request) == "admin":
        models = get_model_list(model_path.resolve(), draft_model_dir)
        models.data.extend(get_lora_model_cards())
    else:
        models = await get_current_model_list()

    if config.model.use_dummy_models:
        models.data[:0] = get_dummy_models()

    return models


# Currently loaded model endpoint
@router.get(
    "/v1/model",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def current_model() -> ModelCard:
    """Returns the currently loaded model."""

    return get_current_model()


@router.get("/props", dependencies=[Depends(check_api_key), Depends(check_model_container)])
async def model_props() -> ModelPropsResponse:
    """
    Returns specific properties of a model for clients.

    To get all properties, use /v1/model instead.
    """

    current_model_card = get_current_model()
    resp = ModelPropsResponse(
        total_slots=current_model_card.parameters.max_batch_size,
        default_generation_settings=ModelDefaultGenerationSettings(
            n_ctx=current_model_card.parameters.max_seq_len,
        ),
    )

    if current_model_card.parameters.prompt_template_content:
        resp.chat_template = current_model_card.parameters.prompt_template_content

    return resp


@router.get("/v1/model/draft/list", dependencies=[Depends(check_api_key)])
async def list_draft_models(request: Request) -> ModelList:
    """
    Lists all draft models in the model directory.

    Requires an admin key to see all draft models.
    """

    if get_key_permission(request) == "admin":
        draft_model_dir = config.draft_model.draft_model_dir
        draft_model_path = pathlib.Path(draft_model_dir)

        models = get_model_list(draft_model_path.resolve())
    else:
        models = await get_current_model_list(model_type="draft")

    return models


# Load model endpoint
@router.post("/v1/model/load", dependencies=[Depends(check_admin_key)])
async def load_model(data: ModelLoadRequest) -> ModelLoadResponse:
    """Loads a model into the model container. This returns an SSE stream."""

    # Verify request parameters
    if not data.model_name:
        error_message = handle_request_error(
            "A model name was not provided for load.",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message)

    model_path = pathlib.Path(config.model.model_dir)
    model_path = model_path / data.model_name

    if not model_path.exists():
        error_message = handle_request_error(
            "Could not find the model path for load. Check model name or config.yml?",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message)

    return EventSourceResponse(stream_model_load(data, model_path), ping=config.network.sse_ping_interval)


# Unload model endpoint
@router.post(
    "/v1/model/unload",
    dependencies=[Depends(check_admin_key), Depends(check_model_container)],
)
async def unload_model():
    """Unloads the currently loaded model."""
    await model.unload_model(skip_wait=True)


@router.post("/v1/download", dependencies=[Depends(check_admin_key)])
async def download_model(request: Request, data: DownloadRequest) -> DownloadResponse:
    """Downloads a model from HuggingFace."""

    try:
        download_task = asyncio.create_task(hf_repo_download(**data.model_dump()))

        # For now, the downloader and request data are 1:1
        download_path = await run_with_request_disconnect(
            request,
            download_task,
            "Download request cancelled by user. Files have been cleaned up.",
        )

        return DownloadResponse(download_path=str(download_path))
    except Exception as exc:
        error_message = handle_request_error(str(exc)).error.message

        raise HTTPException(400, error_message) from exc


# Lora list endpoint
@router.get("/v1/loras", dependencies=[Depends(check_api_key)])
@router.get("/v1/lora/list", dependencies=[Depends(check_api_key)])
async def list_all_loras(request: Request) -> LoraList:
    """
    Lists all LoRAs in the lora directory.

    Requires an admin key to see all LoRAs.
    """

    if get_key_permission(request) == "admin":
        lora_path = pathlib.Path(config.lora.lora_dir)
        loras = get_lora_list(lora_path.resolve())
    else:
        loras = get_active_loras()

    return loras


# Currently loaded loras endpoint
@router.get(
    "/v1/lora",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def active_loras() -> LoraList:
    """Returns the currently loaded loras."""

    return get_active_loras()


# Load lora endpoint
@router.post(
    "/v1/lora/load",
    dependencies=[Depends(check_admin_key), Depends(check_model_container)],
)
async def load_lora(data: LoraLoadRequest) -> LoraLoadResponse:
    """Loads a LoRA into the model container."""

    if not data.loras:
        error_message = handle_request_error(
            "List of loras to load is not found.",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message)

    lora_dir = pathlib.Path(config.lora.lora_dir)
    if not lora_dir.exists():
        error_message = handle_request_error(
            "A parent lora directory does not exist for load. Check your config.yml?",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message)

    load_result = await model.load_loras(lora_dir, **data.model_dump(), skip_wait=data.skip_queue)

    return LoraLoadResponse(
        success=unwrap(load_result.get("success"), []),
        failure=unwrap(load_result.get("failure"), []),
    )


# Unload lora endpoint
@router.post(
    "/v1/lora/unload",
    dependencies=[Depends(check_admin_key), Depends(check_model_container)],
)
async def unload_loras():
    """Unloads the currently loaded loras."""

    await model.unload_loras()


@router.post(
    "/v1/model/requant",
    dependencies=[Depends(check_admin_key), Depends(check_model_container)],
)
async def requantize_layers(request: Request):
    """Per-layer on-demand weight requantization (hot swap, admin only).

    Body: {"target": "int4|q6|int8|fp16"} (all eligible layers) and/or
    {"map": {"<module-key fnmatch | layer index>": "<target>"}}. Enforces the
    never-upcast guard (a layer may only keep or lower precision). Requires the
    model to be IDLE; releases + recaptures CUDA graphs. MP applies the identical
    decision on every rank. Returns a report {requanted, rejected, by_target}."""

    try:
        data = await request.json()
    except Exception:
        data = {}
    if not isinstance(data, dict):
        raise HTTPException(400, "requant: body must be a JSON object")
    spec = {}
    if data.get("target"):
        spec["target"] = data["target"]
    if data.get("map"):
        spec["map"] = data["map"]
    if not spec:
        raise HTTPException(400, "requant: provide 'target' and/or 'map'")

    try:
        report = await model.requantize_layers(spec)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return JSONResponse(content=report)


@router.get("/v1/model/embedding/list", dependencies=[Depends(check_api_key)])
async def list_embedding_models(request: Request) -> ModelList:
    """
    Lists all embedding models in the model directory.

    Requires an admin key to see all embedding models.
    """

    if get_key_permission(request) == "admin":
        embedding_model_dir = config.embeddings.embedding_model_dir
        embedding_model_path = pathlib.Path(embedding_model_dir)

        models = get_model_list(embedding_model_path.resolve())
    else:
        models = await get_current_model_list(model_type="embedding")

    return models


@router.get(
    "/v1/model/embedding",
    dependencies=[Depends(check_api_key), Depends(check_embeddings_container)],
)
async def get_embedding_model() -> ModelCard:
    """Returns the currently loaded embedding model."""
    models = await get_current_model_list(model_type="embedding")

    return models.data[0]


@router.post("/v1/model/embedding/load", dependencies=[Depends(check_admin_key)])
async def load_embedding_model(
    request: Request, data: EmbeddingModelLoadRequest
) -> ModelLoadResponse:
    # Verify request parameters
    if not data.embedding_model_name:
        error_message = handle_request_error(
            "A model name was not provided for load.",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message)

    embedding_model_dir = pathlib.Path(config.embeddings.embedding_model_dir)
    embedding_model_path = embedding_model_dir / data.embedding_model_name

    if not embedding_model_path.exists():
        error_message = handle_request_error(
            "Could not find the embedding model path for load. "
            + "Check model name or config.yml?",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message)

    try:
        load_task = asyncio.create_task(
            model.load_embedding_model(embedding_model_path, **data.model_dump())
        )
        await run_with_request_disconnect(
            request, load_task, "Embedding model load request cancelled by user."
        )
    except Exception as exc:
        error_message = handle_request_error(str(exc)).error.message

        raise HTTPException(400, error_message) from exc

    response = ModelLoadResponse(
        model_type="embedding_model", module=1, modules=1, status="finished"
    )

    return response


@router.post(
    "/v1/model/embedding/unload",
    dependencies=[Depends(check_admin_key), Depends(check_embeddings_container)],
)
async def unload_embedding_model():
    """Unloads the current embedding model."""

    await model.unload_embedding_model()


# Encode tokens endpoint
@router.post(
    "/v1/token/encode",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def encode_tokens(data: TokenEncodeRequest) -> TokenEncodeResponse:
    """Encodes a string or chat completion messages into tokens."""

    mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None

    if isinstance(data.text, str):
        text = data.text
    elif isinstance(data.text, list):
        if "oai" not in config.network.api_servers:
            error_message = handle_request_error(
                "Enable the OAI server to handle chat completion messages.",
                exc_info=False,
            ).error.message

            raise HTTPException(422, error_message)

        if not model.container.prompt_template:
            error_message = handle_request_error(
                "Cannot tokenize chat completion message because "
                + "a prompt template is not set.",
                exc_info=False,
            ).error.message

            raise HTTPException(422, error_message)

        template_vars = {
            **(data.template_vars or {}),
            "add_generation_prompt": False,
        }

        text, mm_embeddings, rendered_template_vars = await format_messages_with_template(
            data.text, template_vars
        )

        # Let encode_tokens be the sole authority on whether BOS is added.
        bos_token = rendered_template_vars.get("bos_token")
        if bos_token and text.startswith(bos_token):
            text = text.removeprefix(bos_token)
    else:
        error_message = handle_request_error(
            "Unable to tokenize the provided text. Check your formatting?",
            exc_info=False,
        ).error.message

        raise HTTPException(422, error_message)

    raw_tokens = model.container.encode_tokens(text, embeddings=mm_embeddings, **data.get_params())
    tokens = unwrap(raw_tokens, [])
    response = TokenEncodeResponse(tokens=tokens, length=len(tokens))

    return response


# Decode tokens endpoint
@router.post(
    "/v1/token/decode",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def decode_tokens(data: TokenDecodeRequest) -> TokenDecodeResponse:
    """Decodes tokens into a string."""

    message = model.container.decode_tokens(data.tokens, **data.get_params())
    response = TokenDecodeResponse(text=unwrap(message, ""))

    return response


@router.get("/v1/auth/permission", dependencies=[Depends(check_api_key)])
async def key_permission(request: Request) -> AuthPermissionResponse:
    """
    Gets the access level/permission of a provided key in headers.

    Priority:
    - X-admin-key
    - X-api-key
    - Authorization
    """

    try:
        permission = get_key_permission(request)
        return AuthPermissionResponse(permission=permission)
    except ValueError as exc:
        error_message = handle_request_error(str(exc)).error.message

        raise HTTPException(400, error_message) from exc


# ---- Multi-user API key management (admin only, hot — no restart) ----


def _validate_mcp_url_entries(entries):
    """Reject malformed MCP allowlist entries at the API boundary (400)."""
    from common.mcp_client import parse_allowlist_entry

    for e in entries:
        try:
            parse_allowlist_entry(e)
        except ValueError as exc:
            raise ValueError(f"invalid MCP allowlist entry: {exc}") from None


@router.get("/v1/auth/keys", dependencies=[Depends(check_admin_key)])
async def keys_list() -> KeyListResponse:
    """List user API keys with their identifiers, ban state, embedding/rerank/
    vision/TTS/ComfyUI access, per-key abuse limits and the immutable registrant IP."""
    return KeyListResponse(keys=[KeyInfo(**uk.model_dump()) for uk in list_user_keys()])


@router.post("/v1/auth/keys/add", dependencies=[Depends(check_admin_key)])
async def keys_add(data: KeyAddRequest) -> KeyAddResponse:
    """Add a user API key (generated if absent). Effective immediately."""
    try:
        if data.mcp_allowed_urls is not None:
            _validate_mcp_url_entries(data.mcp_allowed_urls)
        uk = add_user_key(data.user, data.key, data.allow_embeddings, data.allow_rerank,
                          data.allow_vision, data.allow_tts, data.allow_comfyui,
                          data.allow_mcp, mcp_allowed_urls=data.mcp_allowed_urls)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return KeyAddResponse(key=uk.key, user=uk.user)


@router.post("/v1/auth/keys/remove", dependencies=[Depends(check_admin_key)])
async def keys_remove(data: KeyRemoveRequest) -> KeyOpResponse:
    """Remove a user API key. Effective immediately (next request rejected)."""
    ok = remove_user_key(data.key)
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/ban", dependencies=[Depends(check_admin_key)])
async def keys_ban(data: KeyBanRequest) -> KeyOpResponse:
    """Ban or unban a user API key. Effective immediately."""
    ok = set_user_key_banned(data.key, data.banned)
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/embeddings", dependencies=[Depends(check_admin_key)])
async def keys_embeddings(data: KeyEmbeddingsRequest) -> KeyOpResponse:
    """Grant or revoke embedding-model access (/v1/embeddings) for a user key.
    Effective immediately (no restart)."""
    ok = set_user_key_embeddings(data.key, data.allowed)
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/rerank", dependencies=[Depends(check_admin_key)])
async def keys_rerank(data: KeyRerankRequest) -> KeyOpResponse:
    """Grant or revoke rerank-model access (/rerank, /v1/rerank) for a user key.
    Effective immediately (no restart)."""
    ok = set_user_key_rerank(data.key, data.allowed)
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/vision", dependencies=[Depends(check_admin_key)])
async def keys_vision(data: KeyVisionRequest) -> KeyOpResponse:
    """Grant or revoke vision (image input on chat completions) for a user key.
    Effective immediately (no restart)."""
    ok = set_user_key_vision(data.key, data.allowed)
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/tts", dependencies=[Depends(check_admin_key)])
async def keys_tts(data: KeyTtsRequest) -> KeyOpResponse:
    """Grant or revoke TTS-proxy access (/v1/audio/speech, /v1/audio/voices) for
    a user key. Effective immediately (no restart)."""
    ok = set_user_key_tts(data.key, data.allowed)
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/comfyui", dependencies=[Depends(check_admin_key)])
async def keys_comfyui(data: KeyComfyuiRequest) -> KeyOpResponse:
    """Grant or revoke ComfyUI-proxy access (/v1/comfyui/*) for a user key.
    Effective immediately (no restart)."""
    ok = set_user_key_comfyui(data.key, data.allowed)
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/mcp", dependencies=[Depends(check_admin_key)])
async def keys_mcp(data: KeyMcpRequest) -> KeyOpResponse:
    """Grant or revoke MCP-bridge access (/v1/web/mcp/*) for a user key.
    ``allowed_urls`` (optional) also sets the key's MCP URL narrowing list
    ([] clears it; absent leaves it unchanged). Effective immediately."""
    try:
        if data.allowed_urls is not None:
            _validate_mcp_url_entries(data.allowed_urls)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    ok = set_user_key_mcp(data.key, data.allowed, data.allowed_urls)
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/limits", dependencies=[Depends(check_admin_key)])
async def keys_limits(data: KeyLimitsRequest) -> KeyOpResponse:
    """Set per-key abuse limits (max_tokens, max_prompt_tokens, uncached-input
    token budgets per min/hour, request rates per sec/min/hour). 0 = unlimited,
    null = fall back to the config limits: default. Effective immediately.
    The registrant IP on a key is immutable and never touched here."""
    try:
        ok = set_user_key_limits(data.key, data.limits)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return KeyOpResponse(success=ok, detail="" if ok else "key not found or no valid fields")


@router.post("/v1/auth/keys/sync-quota", dependencies=[Depends(check_admin_key)])
async def keys_sync_quota(data: KeySyncQuotaRequest) -> KeyOpResponse:
    """Set a key's encrypted-sync storage quota in MB (0 = unlimited; null =
    config web.sync_default_quota_mb default, 1 GB). Effective immediately."""
    try:
        ok = set_user_key_sync_quota(data.key, data.quota_mb)
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return KeyOpResponse(success=ok, detail="" if ok else "key not found")


@router.post("/v1/auth/keys/sync-clear", dependencies=[Depends(check_admin_key)])
async def keys_sync_clear(data: KeySyncClearRequest) -> KeyOpResponse:
    """Clear a key's encrypted sync DATA (records + manifest) but keep its salt,
    so the user keeps their passphrase and re-syncs into an empty store. Admin
    maintenance / quota relief. Effective immediately; cannot be undone."""
    import asyncio
    from endpoints.web.sync import clear_key_sync

    removed = await asyncio.to_thread(clear_key_sync, data.key, False)
    return KeyOpResponse(success=True, detail=f"cleared {removed['records']} records (passphrase kept)")


@router.post("/v1/auth/keys/sync-reset", dependencies=[Depends(check_admin_key)])
async def keys_sync_reset(data: KeySyncClearRequest) -> KeyOpResponse:
    """Reset a key's encrypted sync: delete data AND the salt so the user can set
    a NEW passphrase (forgotten-passphrase reset). The old cloud data is
    unrecoverable. Effective immediately; cannot be undone."""
    import asyncio
    from endpoints.web.sync import clear_key_sync

    removed = await asyncio.to_thread(clear_key_sync, data.key, True)
    return KeyOpResponse(success=True, detail=f"reset: cleared {removed['records']} records + salt (new passphrase required)")


@router.post("/v1/auth/reload", dependencies=[Depends(check_admin_key)])
async def keys_reload() -> KeyOpResponse:
    """Re-read api_tokens.yml (hot reload of manual file edits)."""
    ok = reload_auth_keys()
    return KeyOpResponse(success=ok, detail="" if ok else "auth disabled or read failed")


@router.get("/v1/templates", dependencies=[Depends(check_api_key)])
@router.get("/v1/template/list", dependencies=[Depends(check_api_key)])
async def list_templates(request: Request) -> TemplateList:
    """
    Get a list of all templates.

    Requires an admin key to see all templates.
    """

    template_strings = []
    if get_key_permission(request) == "admin":
        templates = get_all_templates()
        template_strings = [template.stem for template in templates]
    else:
        if model.container and model.container.prompt_template:
            template_strings.append(model.container.prompt_template.name)

    return TemplateList(data=template_strings)


@router.post(
    "/v1/template/switch",
    dependencies=[Depends(check_admin_key), Depends(check_model_container)],
)
async def switch_template(data: TemplateSwitchRequest):
    """Switch the currently loaded template."""

    if not data.prompt_template_name:
        error_message = handle_request_error(
            "New template name not found.",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message)

    try:
        template_path = pathlib.Path("templates") / data.prompt_template_name
        model.container.prompt_template = await PromptTemplate.from_file(template_path)
    except FileNotFoundError as e:
        error_message = handle_request_error(
            f"The template name {data.prompt_template_name} doesn't exist. "
            + "Check the spelling?",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message) from e


@router.post(
    "/v1/template/unload",
    dependencies=[Depends(check_admin_key), Depends(check_model_container)],
)
async def unload_template():
    """Unloads the currently selected template"""

    model.container.prompt_template = None


# Sampler override endpoints
@router.get("/v1/sampling/overrides", dependencies=[Depends(check_api_key)])
@router.get("/v1/sampling/override/list", dependencies=[Depends(check_api_key)])
async def list_sampler_overrides(request: Request) -> SamplerOverrideListResponse:
    """
    List all currently applied sampler overrides.

    Requires an admin key to see all override presets.
    """

    if get_key_permission(request) == "admin":
        presets = sampling.get_all_presets()
    else:
        presets = []

    return SamplerOverrideListResponse(presets=presets, **sampling.overrides_container.model_dump())


@router.post(
    "/v1/sampling/override/switch",
    dependencies=[Depends(check_admin_key)],
)
async def switch_sampler_override(data: SamplerOverrideSwitchRequest):
    """Switch the currently loaded override preset"""

    if data.preset:
        try:
            await sampling.overrides_from_file(data.preset)
        except FileNotFoundError as e:
            error_message = handle_request_error(
                f"Sampler override preset with name {data.preset} does not exist. "
                + "Check the spelling?",
                exc_info=False,
            ).error.message

            raise HTTPException(400, error_message) from e
    elif data.overrides:
        sampling.overrides_from_dict(data.overrides)
    else:
        error_message = handle_request_error(
            "A sampler override preset or dictionary wasn't provided.",
            exc_info=False,
        ).error.message

        raise HTTPException(400, error_message)


@router.post(
    "/v1/sampling/override/unload",
    dependencies=[Depends(check_admin_key)],
)
async def unload_sampler_override():
    """Unloads the currently selected override preset"""

    sampling.overrides_from_dict({})
