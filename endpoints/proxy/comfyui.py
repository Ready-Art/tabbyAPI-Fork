"""ComfyUI proxy: authenticated passthrough of the ComfyUI workflow API under
/v1/comfyui/*, with per-key ownership isolation.

ComfyUI itself has no authentication and a single global queue/history, so the
proxy adds the multi-tenant layer:

  * every route requires an API key with ComfyUI access (allow_comfyui) and
    passes the per-key request rate limits,
  * a user key only sees ITS OWN prompts: /history and /queue are filtered,
    /history/{id} and /view answer 404 for other keys' items. Output files
    become visible to a key when its history entries are fetched (or when it
    uploads them); the legacy api/admin keys see everything,
  * destructive/admin endpoints (/free, /interrupt, queue/history clears,
    /userdata, /users) are NOT proxied at all,
  * the /ws websocket is proxied with execution events filtered by prompt
    ownership (auth via ?api_key= for browser clients, or the usual headers),
  * the internal upstream URL never appears in responses or errors.

Ownership records live in memory (they mirror ComfyUI's own queue/history
lifetime); after a tabbyAPI restart a key's earlier prompts are no longer
visible (fail-closed).
"""

import asyncio
import json
import uuid
from typing import Optional
from urllib.parse import quote

import aiohttp
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse

import common.auth as auth
from common.auth import (
    _set_request_key,
    check_api_key,
    check_comfyui_permission,
    comfyui_allowed_for_key,
    current_api_key,
    current_user_id,
)
from common.key_limits import _exempt, check_key_rate_limit, check_request
from common.logger import xlogger
from common.tabby_config import config
from endpoints.proxy.client import (
    get_session,
    open_upstream,
    read_json_body,
    stream_response,
)

router = APIRouter()

_DEPS = [
    Depends(check_api_key),
    Depends(check_comfyui_permission),
    Depends(check_key_rate_limit),
]

_SERVICE = "ComfyUI"
_PREFIX = "/v1/comfyui"
_MAX_UPLOAD_BYTES = 64 * 1024 * 1024

# prompt_id -> key_id, and key_id -> ordered set of (filename, subfolder, type).
# Only touched from the event loop (no awaits inside mutations).
_owners: dict = {}
_files: dict = {}
_MAX_OWNERS = 20000
_MAX_FILES_PER_KEY = 5000


def _key_id(key: str) -> str:
    import hashlib

    return hashlib.sha256(key.encode("utf8")).hexdigest()[:32]


def _url(path: str) -> str:
    return config.proxy.comfyui.base_url.rstrip("/") + path


def _timeout() -> float:
    return config.proxy.comfyui.timeout


def _remember_prompt(prompt_id: str, key: Optional[str]):
    if not prompt_id or _exempt(key):
        return
    if len(_owners) >= _MAX_OWNERS:
        _owners.pop(next(iter(_owners)))
    _owners[prompt_id] = _key_id(key)


def _remember_file(key: Optional[str], filename: str, subfolder: str, type_: str):
    if not filename or _exempt(key):
        return
    entries = _files.setdefault(_key_id(key), {})
    if len(entries) >= _MAX_FILES_PER_KEY:
        entries.pop(next(iter(entries)))
    entries[(filename, subfolder or "", type_ or "output")] = None


def _owns_prompt(prompt_id: str, key: Optional[str]) -> bool:
    return _exempt(key) or _owners.get(prompt_id) == _key_id(key)


def _owns_file(key: Optional[str], filename: str, subfolder: str, type_: str) -> bool:
    if _exempt(key):
        return True
    entries = _files.get(_key_id(key)) or {}
    return (filename, subfolder or "", type_ or "output") in entries


def _record_history_files(key: Optional[str], history: dict):
    """Register every output file referenced by a key's history entries so a
    later /view of those files is allowed."""
    if _exempt(key):
        return
    for entry in history.values():
        if not isinstance(entry, dict):
            continue
        for node_output in (entry.get("outputs") or {}).values():
            if not isinstance(node_output, dict):
                continue
            for value in node_output.values():
                if not isinstance(value, list):
                    continue
                for item in value:
                    if isinstance(item, dict) and item.get("filename"):
                        _remember_file(
                            key,
                            item["filename"],
                            item.get("subfolder", ""),
                            item.get("type", "output"),
                        )


def _log_prompt(request: Request, prompt_id: str):
    if not config.logging.log_request_summary:
        return
    request_id = (getattr(request.state, "id", "") or "")[:8]
    user = current_user_id.get()
    xlogger.info(f"Proxy ComfyUI {request_id}: user={user or '-'} prompt={prompt_id}")


# --------------------------------------------------------------- workflow API


@router.post("/v1/comfyui/prompt", dependencies=_DEPS)
async def submit_prompt(request: Request):
    """Queue a workflow (ComfyUI API-format graph). Body: {"prompt": {...},
    "client_id"?: ...}. Returns {"prompt_id", "number"}."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Body must be a JSON object.") from None
    if not isinstance(body, dict) or "prompt" not in body:
        raise HTTPException(400, "Body must be a JSON object containing a 'prompt' workflow graph.")

    resp = await open_upstream("POST", _url("/prompt"), service=_SERVICE, timeout=_timeout(), json=body)
    data = await read_json_body(resp, service=_SERVICE)
    if isinstance(data, dict) and data.get("prompt_id"):
        _remember_prompt(data["prompt_id"], current_api_key.get())
        _log_prompt(request, data["prompt_id"])
    return JSONResponse(data)


@router.get("/v1/comfyui/history", dependencies=_DEPS)
async def history_all():
    """Completed prompts — filtered to the calling key's own submissions."""
    resp = await open_upstream("GET", _url("/history"), service=_SERVICE, timeout=_timeout())
    data = await read_json_body(resp, service=_SERVICE)
    key = current_api_key.get()
    if isinstance(data, dict):
        if not _exempt(key):
            kid = _key_id(key)
            data = {pid: entry for pid, entry in data.items() if _owners.get(pid) == kid}
        _record_history_files(key, data)
    return JSONResponse(data)


@router.get("/v1/comfyui/history/{prompt_id}", dependencies=_DEPS)
async def history_one(prompt_id: str):
    """One prompt's history (outputs included). 404 for other keys' prompts."""
    key = current_api_key.get()
    if not _owns_prompt(prompt_id, key):
        raise HTTPException(404, "Prompt not found.")
    resp = await open_upstream(
        "GET", _url("/history/" + quote(prompt_id, safe="")), service=_SERVICE, timeout=_timeout()
    )
    data = await read_json_body(resp, service=_SERVICE)
    if isinstance(data, dict):
        _record_history_files(key, data)
    return JSONResponse(data)


@router.get("/v1/comfyui/queue", dependencies=_DEPS)
async def queue():
    """Running/pending queue — filtered to the calling key's own prompts."""
    resp = await open_upstream("GET", _url("/queue"), service=_SERVICE, timeout=_timeout())
    data = await read_json_body(resp, service=_SERVICE)
    key = current_api_key.get()
    if isinstance(data, dict) and not _exempt(key):
        kid = _key_id(key)
        for field in ("queue_running", "queue_pending"):
            items = data.get(field)
            if isinstance(items, list):
                data[field] = [
                    item
                    for item in items
                    if isinstance(item, list) and len(item) > 1 and _owners.get(item[1]) == kid
                ]
    return JSONResponse(data)


@router.get("/v1/comfyui/view", dependencies=_DEPS)
async def view(request: Request):
    """Fetch an output/input image. Only files belonging to the calling key
    (seen in its history or uploaded by it) are visible."""
    params = dict(request.query_params)
    filename = params.get("filename")
    if not filename:
        raise HTTPException(400, "Missing 'filename' query parameter.")
    key = current_api_key.get()
    if not _owns_file(key, filename, params.get("subfolder", ""), params.get("type", "output")):
        raise HTTPException(404, "File not found.")
    resp = await open_upstream(
        "GET", _url("/view"), service=_SERVICE, timeout=_timeout(), params=params
    )
    return await stream_response(resp, default_content_type="image/png")


@router.post("/v1/comfyui/upload/image", dependencies=_DEPS)
@router.post("/v1/comfyui/upload/mask", dependencies=_DEPS)
async def upload(request: Request):
    """Multipart image/mask upload (field 'image', optional 'overwrite',
    'subfolder', 'type'). The uploaded file becomes visible to this key."""
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(400, "Uploads must be multipart/form-data.")
    body = await request.body()
    if len(body) > _MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Upload exceeds the 64 MiB size limit.")
    path = request.url.path[len(_PREFIX):]
    resp = await open_upstream(
        "POST",
        _url(path),
        service=_SERVICE,
        timeout=_timeout(),
        data=body,
        headers={"Content-Type": content_type},
    )
    data = await read_json_body(resp, service=_SERVICE)
    if isinstance(data, dict) and data.get("name"):
        _remember_file(
            current_api_key.get(),
            data["name"],
            data.get("subfolder", ""),
            data.get("type", "input"),
        )
    return JSONResponse(data)


# ------------------------------------------------------------- read-only info


@router.get("/v1/comfyui/system_stats", dependencies=_DEPS)
@router.get("/v1/comfyui/embeddings", dependencies=_DEPS)
@router.get("/v1/comfyui/extensions", dependencies=_DEPS)
@router.get("/v1/comfyui/features", dependencies=_DEPS)
@router.get("/v1/comfyui/object_info", dependencies=_DEPS)
async def info_passthrough(request: Request):
    path = request.url.path[len(_PREFIX):]
    resp = await open_upstream(
        "GET", _url(path), service=_SERVICE, timeout=_timeout(), params=dict(request.query_params)
    )
    data = await read_json_body(resp, service=_SERVICE)
    return JSONResponse(data)


@router.get("/v1/comfyui/object_info/{node_class}", dependencies=_DEPS)
async def object_info_one(node_class: str):
    resp = await open_upstream(
        "GET",
        _url("/object_info/" + quote(node_class, safe="")),
        service=_SERVICE,
        timeout=_timeout(),
    )
    data = await read_json_body(resp, service=_SERVICE)
    return JSONResponse(data)


@router.get("/v1/comfyui/models/{folder}", dependencies=_DEPS)
async def models_folder(folder: str):
    resp = await open_upstream(
        "GET",
        _url("/models/" + quote(folder, safe="")),
        service=_SERVICE,
        timeout=_timeout(),
    )
    data = await read_json_body(resp, service=_SERVICE)
    return JSONResponse(data)


# ------------------------------------------------------------------ websocket


def _ws_key(websocket: WebSocket) -> Optional[str]:
    """Browser WebSocket clients cannot set headers — accept the key from the
    query string (?api_key= / ?token=) as well as the usual auth headers."""
    key = websocket.query_params.get("api_key") or websocket.query_params.get("token")
    if key:
        return key
    headers = websocket.headers
    key = headers.get("x-api-key") or headers.get("x-admin-key")
    if key:
        return key
    authorization = headers.get("authorization")
    if authorization:
        parts = authorization.split(" ")
        if len(parts) >= 2 and parts[0].lower() == "bearer":
            return parts[1]
    return None


def _ws_message_allowed(raw: str, key: Optional[str]) -> bool:
    """Execution events carry a prompt_id — forward only the key's own.
    Status/progress messages without a prompt_id pass through."""
    if _exempt(key):
        return True
    try:
        message = json.loads(raw)
    except Exception:
        return True
    data = message.get("data") if isinstance(message, dict) else None
    prompt_id = data.get("prompt_id") if isinstance(data, dict) else None
    if prompt_id is None:
        return True
    return _owners.get(prompt_id) == _key_id(key)


@router.websocket("/v1/comfyui/ws")
async def ws_proxy(websocket: WebSocket):
    # Read the key store through the module — it is replaced at load/reload,
    # so a from-import would snapshot None (or a stale store).
    key = _ws_key(websocket)
    if not auth.DISABLE_AUTH:
        if key is None or auth.AUTH_KEYS is None or not auth.AUTH_KEYS.verify_key(key, "api_key"):
            await websocket.accept()
            await websocket.close(code=4401, reason="Invalid API key")
            return
        if not comfyui_allowed_for_key(key):
            await websocket.accept()
            await websocket.close(code=4403, reason="ComfyUI access not granted for this key")
            return
        try:
            check_request(key)
        except HTTPException:
            await websocket.accept()
            await websocket.close(code=4429, reason="Rate limit exceeded")
            return
        _set_request_key(key)

    await websocket.accept()

    base = config.proxy.comfyui.base_url.rstrip("/")
    ws_base = base.replace("https://", "wss://").replace("http://", "ws://")
    client_id = websocket.query_params.get("clientId") or uuid.uuid4().hex
    try:
        upstream = await get_session().ws_connect(
            ws_base + "/ws", params={"clientId": client_id}, timeout=15, heartbeat=30
        )
    except Exception as e:
        xlogger.debug(f"[proxy] ComfyUI ws upstream unreachable: {type(e).__name__}: {e}")
        await websocket.close(code=4502, reason="ComfyUI service unavailable")
        return

    async def client_to_upstream():
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                text = message.get("text")
                if text is not None:
                    await upstream.send_str(text)
                elif message.get("bytes") is not None:
                    await upstream.send_bytes(message["bytes"])
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            await upstream.close()

    async def upstream_to_client():
        try:
            async for message in upstream:
                if message.type == aiohttp.WSMsgType.TEXT:
                    if _ws_message_allowed(message.data, key):
                        await websocket.send_text(message.data)
                elif message.type == aiohttp.WSMsgType.BINARY:
                    await websocket.send_bytes(message.data)
                elif message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
        except (WebSocketDisconnect, RuntimeError, ConnectionResetError):
            pass
        finally:
            try:
                await websocket.close()
            except RuntimeError:
                pass

    tasks = [asyncio.create_task(client_to_upstream()), asyncio.create_task(upstream_to_client())]
    try:
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    finally:
        await upstream.close()


def reset_for_tests():
    _owners.clear()
    _files.clear()