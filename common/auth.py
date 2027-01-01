"""
This method of authorization is pretty insecure, but since TabbyAPI is a local
application, it should be fine.
"""

import aiofiles
import io
import secrets
import threading
from contextvars import ContextVar
from ruamel.yaml import YAML
from fastapi import Header, HTTPException, Request
from pydantic import BaseModel, Field
from loguru import logger
from common.logger import xlogger
from typing import List, Optional

from common.utils import coalesce

# Request-scoped authenticated key token. Set by the auth dependencies below and
# read by the exllamav2 fork to derive the DEFAULT prefix-cache namespace when a
# request carries no explicit cache_salt (per-key isolation; the raw key is never
# persisted -- the fork hashes it). None when auth is disabled.
current_api_key: ContextVar[Optional[str]] = ContextVar("current_api_key", default=None)

# Request-scoped user identifier of the authenticated key (username/org/email),
# shown in the console request-summary line. None when auth is disabled/unknown.
current_user_id: ContextVar[Optional[str]] = ContextVar("current_user_id", default=None)

# Request-scoped origin of the request ("beavernet" for requests routed
# in-process by the built-in BeaverNet agent, None otherwise). Set only
# by common/beavernet.py -- never from a client header -- so model.py
# can capture the BeaverNet-specific max_reprocess_tokens cap onto
# the job at creation time (jobs run in a worker thread, where the
# request ContextVar is not visible to the reprocess gate).
current_source: ContextVar[Optional[str]] = ContextVar("current_source", default=None)

# Request-scoped remote tenant token for BeaverNet-routed requests. The built-in
# agent authenticates every remote request with the SAME local API key, so the
# per-key salt alone would pool all remote tenants into one cache namespace (and
# into the local key's). Set only by common/beavernet.py from the remote
# credential forwarded by the relay; effective_cache_salt mixes it in so each
# remote tenant isolates (and cross-tenant eviction tiers the previous lineage).
current_remote_tenant: ContextVar[Optional[str]] = ContextVar("current_remote_tenant", default=None)


def effective_cache_salt(explicit: Optional[str]) -> str:
    """Resolve the prefix-cache namespace for a request.

    An explicit cache_salt wins (lets users who SHARE a key still isolate
    themselves). Otherwise default to the authenticated API key so each key
    isolates automatically (multi-user keys). The key is HASHED (sha256, 128-bit
    prefix) -- the raw secret is never persisted into cache metadata or logs.
    Auth disabled / no key -> "" (the default shared namespace, backward compat).

    BeaverNet-routed requests additionally mix in the remote tenant token: the
    agent uses one local key for every remote user, so without this they would
    all share the local key's namespace (cross-tenant cache reuse / eviction).
    """
    if explicit:
        return explicit
    key = current_api_key.get()
    if key:
        import hashlib
        base = hashlib.sha256(key.encode("utf8")).hexdigest()[:32]
        tenant = current_remote_tenant.get()
        if tenant:
            return hashlib.sha256((base + ":" + tenant).encode("utf8")).hexdigest()[:32]
        return base
    return ""


def _request_ip(request: Optional[Request]) -> Optional[str]:
    """Client IP for per-key login history. X-Forwarded-For ONLY behind a trusted
    proxy (web.trust_proxy); otherwise the socket address (spoof-proof). Mirrors
    key_registration.client_ip without importing it (avoids a cycle)."""
    if request is None:
        return None
    try:
        from common.tabby_config import config

        if getattr(config.web, "trust_proxy", False):
            xff = request.headers.get("x-forwarded-for")
            if xff:
                return xff.split(",")[0].strip()
        return request.client.host if request.client else None
    except Exception:
        return None


def _set_request_key(test_key: Optional[str], ip: Optional[str] = None):
    """Record the authenticated key + its user identifier for this request."""
    current_api_key.set(test_key)
    current_user_id.set(AUTH_KEYS.user_for_key(test_key) if (AUTH_KEYS and test_key) else None)
    # Timestamped per-key usage + IP history (unused-key auto-removal + admin view).
    if test_key:
        try:
            from common import key_usage

            key_usage.record(test_key, ip)
        except Exception:
            pass


class UserKey(BaseModel):
    """A user API key with an identifier (username/org/email) and a ban flag.
    Managed hot (add/remove/ban) via the admin endpoints without a restart.

    ``allow_embeddings`` gates the /v1/embeddings endpoint, ``allow_rerank``
    gates /rerank + /v1/rerank, ``allow_vision`` gates image input on chat
    completions, ``allow_tts`` gates the /v1/audio/speech TTS proxy,
    ``allow_comfyui`` gates the /v1/comfyui/* ComfyUI proxy and ``allow_mcp``
    gates the /v1/web/mcp/* MCP bridge for this key
    (opt-in per key; the legacy api_key/admin_key always have access).
    ``mcp_allowed_urls`` optionally narrows the MCP URLs this key may reach
    (same entry grammar as config mcp.allowed_urls; None/empty = inherit the
    global boundary only; non-empty = intersection with the global list).

    Per-key abuse limits (None = fall back to config ``limits:`` defaults;
    0 = unlimited): max_tokens, max_prompt_tokens, token_budget_per_min/hour
    (UNCACHED input tokens), rate_per_sec/min/hour (request counts).

    ``ip`` is the registrant's client IP, written ONCE at registration approval
    and never updated or cleared by any key mutation (all mutators copy with
    explicit field updates). An append-only audit line is also written at
    approval (key_ip_audit.jsonl) so the record survives key removal."""

    key: str
    user: str = ""
    banned: bool = False
    allow_embeddings: bool = False
    allow_rerank: bool = False
    allow_vision: bool = False
    allow_tts: bool = False
    allow_comfyui: bool = False
    allow_mcp: bool = False
    mcp_allowed_urls: Optional[List[str]] = None
    max_tokens: Optional[int] = None
    max_prompt_tokens: Optional[int] = None
    token_budget_per_min: Optional[int] = None
    token_budget_per_hour: Optional[int] = None
    rate_per_sec: Optional[int] = None
    rate_per_min: Optional[int] = None
    rate_per_hour: Optional[int] = None
    ip: Optional[str] = None
    # Encrypted-sync storage quota in MB (None = config web.sync_default_quota_mb,
    # 0 = unlimited). Enforced by /v1/web/sync/* PUTs; set via /v1/auth/keys/sync-quota.
    sync_quota_mb: Optional[int] = None


class AuthKeys(BaseModel):
    """
    This class represents the authentication keys for the application.
    It contains two types of keys: 'api_key' and 'admin_key'.
    The 'api_key' is used for general API calls, while the 'admin_key'
    is used for administrative tasks. The class also provides a method
    to verify if a given key matches the stored 'api_key' or 'admin_key'.

    ``user_keys`` adds multiple per-user API keys (each with an identifier and
    ban flag) alongside the legacy single api_key. Any non-banned user key is
    valid for general API calls; the admin key remains valid for everything.
    """

    api_key: str
    admin_key: str
    user_keys: List[UserKey] = Field(default_factory=list)

    def verify_key(self, test_key: str, key_type: str):
        """Verify if a given key matches the stored key."""
        if key_type == "admin_key":
            return test_key == self.admin_key
        if key_type == "api_key":
            # Admin keys are valid for all API calls
            if test_key == self.api_key or test_key == self.admin_key:
                return True
            # Any non-banned user key is valid for general API calls
            for uk in self.user_keys:
                if uk.key == test_key and not uk.banned:
                    return True
            return False
        return False

    def user_for_key(self, test_key: str) -> Optional[str]:
        """Identifier for console logging: the user key's user, or a label for
        the legacy admin/api keys. None if the key is unknown."""
        for uk in self.user_keys:
            if uk.key == test_key:
                return uk.user or "(unnamed)"
        if test_key == self.admin_key:
            return "admin"
        if test_key == self.api_key:
            return "api"
        return None


# Global auth constants
AUTH_KEYS: Optional[AuthKeys] = None
DISABLE_AUTH: bool = False

# Serializes hot mutations + persistence of the key store (admin endpoints).
_key_lock = threading.Lock()


async def load_auth_keys(disable_from_config: bool):
    """Load the authentication keys from api_tokens.yml. If the file does not
    exist, generate new keys and save them to api_tokens.yml."""
    global AUTH_KEYS
    global DISABLE_AUTH

    DISABLE_AUTH = disable_from_config
    if disable_from_config:
        xlogger.warning(
            "Disabling authentication makes your instance vulnerable. "
            "Set the `disable_auth` flag to False in config.yml if you "
            "want to share this instance with others."
        )

        return

    # Create a temporary YAML parser
    yaml = YAML(typ=["rt", "safe"])

    try:
        async with aiofiles.open("api_tokens.yml", "r", encoding="utf8") as auth_file:
            contents = await auth_file.read()
            auth_keys_dict = yaml.load(contents)
            AUTH_KEYS = AuthKeys.model_validate(auth_keys_dict)
    except FileNotFoundError:
        new_auth_keys = AuthKeys(api_key=secrets.token_hex(16), admin_key=secrets.token_hex(16))
        AUTH_KEYS = new_auth_keys

        async with aiofiles.open("api_tokens.yml", "w", encoding="utf8") as auth_file:
            string_stream = io.StringIO()
            yaml.dump(AUTH_KEYS.model_dump(), string_stream)

            await auth_file.write(string_stream.getvalue())

    logger.info(
        f"Your API key is: {AUTH_KEYS.api_key}\n"
        f"Your admin key is: {AUTH_KEYS.admin_key}\n"
        "If these keys get compromised, make sure to delete api_tokens.yml "
        "and restart the server. Have fun!"
    )


def get_key_permission(request: Request):
    """
    Gets the key permission from a request.

    Internal only! Use the depends functions for incoming requests.
    """

    # Give full admin permissions if auth is disabled
    if DISABLE_AUTH:
        return "admin"

    # Hyphens are okay here
    test_key = coalesce(
        request.headers.get("x-admin-key"),
        request.headers.get("x-api-key"),
        request.headers.get("authorization"),
    )

    if test_key is None:
        raise ValueError("The provided authentication key is missing.")

    if test_key.lower().startswith("bearer"):
        test_key = test_key.split(" ")[1]

    ip = _request_ip(request)
    if AUTH_KEYS.verify_key(test_key, "admin_key"):
        _set_request_key(test_key, ip)
        return "admin"
    elif AUTH_KEYS.verify_key(test_key, "api_key"):
        _set_request_key(test_key, ip)
        return "api"
    else:
        raise ValueError("The provided authentication key is invalid.")


def key_is_banned(test_key: Optional[str]) -> bool:
    """True if the key matches a banned user key (legacy api/admin keys never ban)."""
    if not test_key or AUTH_KEYS is None:
        return False
    return any(uk.key == test_key and uk.banned for uk in AUTH_KEYS.user_keys)


def _reject_invalid_key(test_key: Optional[str]):
    """Reject a key that failed verify_key: a banned key gets a clear 403 (so a
    banned user cannot log in — including E2EE sync — until the ban is lifted);
    anything else gets a generic 401."""
    if key_is_banned(test_key):
        raise HTTPException(403, "This API key is banned. Contact an admin to lift the ban.")
    raise HTTPException(401, "Invalid API key")


async def check_api_key(request: Request, x_api_key: str = Header(None), authorization: str = Header(None)):
    """Check if the API key is valid."""

    # Allow request if auth is disabled
    if DISABLE_AUTH:
        return

    ip = _request_ip(request)
    if x_api_key:
        if not AUTH_KEYS.verify_key(x_api_key, "api_key"):
            _reject_invalid_key(x_api_key)
        _set_request_key(x_api_key, ip)
        return x_api_key

    if authorization:
        split_key = authorization.split(" ")
        if len(split_key) < 2:
            raise HTTPException(401, "Invalid API key")
        if split_key[0].lower() != "bearer" or not AUTH_KEYS.verify_key(split_key[1], "api_key"):
            _reject_invalid_key(split_key[1] if len(split_key) >= 2 else None)

        _set_request_key(split_key[1], ip)
        return authorization

    raise HTTPException(401, "Please provide an API key")


async def check_admin_key(request: Request, x_admin_key: str = Header(None), authorization: str = Header(None)):
    """Check if the admin key is valid."""

    # Allow request if auth is disabled
    if DISABLE_AUTH:
        return

    ip = _request_ip(request)
    if x_admin_key:
        if not AUTH_KEYS.verify_key(x_admin_key, "admin_key"):
            raise HTTPException(401, "Invalid admin key")
        _set_request_key(x_admin_key, ip)
        return x_admin_key

    if authorization:
        split_key = authorization.split(" ")
        if len(split_key) < 2:
            raise HTTPException(401, "Invalid admin key")
        if split_key[0].lower() != "bearer" or not AUTH_KEYS.verify_key(split_key[1], "admin_key"):
            raise HTTPException(401, "Invalid admin key")
        _set_request_key(split_key[1], ip)
        return authorization

    raise HTTPException(401, "Please provide an admin key")


# ---- Hot multi-user-key management (no restart) ----
#
# The admin endpoints mutate AUTH_KEYS.user_keys in memory AND persist to
# api_tokens.yml, so changes take effect on the very next request without a
# server restart. reload_auth_keys() re-reads the file for manual edits.

def _persist_keys():
    """Write the current key store to api_tokens.yml (caller holds _key_lock)."""
    yaml = YAML(typ=["rt", "safe"])
    string_stream = io.StringIO()
    yaml.dump(AUTH_KEYS.model_dump(), string_stream)
    with open("api_tokens.yml", "w", encoding="utf8") as f:
        f.write(string_stream.getvalue())


def reload_auth_keys() -> bool:
    """Re-read api_tokens.yml into the live store (hot reload of manual edits).
    Returns False if auth is disabled or the file cannot be read/parsed."""
    global AUTH_KEYS
    if DISABLE_AUTH or AUTH_KEYS is None:
        return False
    try:
        yaml = YAML(typ=["rt", "safe"])
        with open("api_tokens.yml", "r", encoding="utf8") as f:
            data = yaml.load(f)
        new_keys = AuthKeys.model_validate(data)
        with _key_lock:
            AUTH_KEYS = new_keys
        return True
    except Exception as e:
        xlogger.warning(f"[auth] key reload failed ({type(e).__name__}: {e})")
        return False


def list_user_keys() -> List[UserKey]:
    if AUTH_KEYS is None:
        return []
    return [uk.model_copy() for uk in AUTH_KEYS.user_keys]


def add_user_key(
    user: str,
    key: Optional[str] = None,
    allow_embeddings: bool = False,
    allow_rerank: bool = False,
    allow_vision: bool = False,
    allow_tts: bool = False,
    allow_comfyui: bool = False,
    allow_mcp: bool = False,
    mcp_allowed_urls: Optional[List[str]] = None,
    ip: Optional[str] = None,
    limits: Optional[dict] = None,
) -> UserKey:
    """Add a user key (generate a random one if absent). Raises ValueError on a
    duplicate key. Persists immediately; effective without restart.

    ``ip`` (registrant client IP) is written once here and never mutated later.
    ``limits`` optionally sets per-key abuse limits at creation.
    ``mcp_allowed_urls`` optionally narrows the key's MCP URLs at creation."""
    if AUTH_KEYS is None:
        raise ValueError("Auth is disabled; no key store")
    key = key or secrets.token_hex(16)
    limit_fields = {
        k: int(v) for k, v in (limits or {}).items()
        if k in _LIMIT_FIELDS and v is not None
    }
    with _key_lock:
        if any(uk.key == key for uk in AUTH_KEYS.user_keys) or key in (AUTH_KEYS.api_key, AUTH_KEYS.admin_key):
            raise ValueError("Key already exists")
        uk = UserKey(
            key=key, user=user or "", banned=False,
            allow_embeddings=allow_embeddings, allow_rerank=allow_rerank,
            allow_vision=allow_vision, allow_tts=allow_tts,
            allow_comfyui=allow_comfyui, allow_mcp=allow_mcp,
            mcp_allowed_urls=mcp_allowed_urls or None, ip=ip, **limit_fields,
        )
        AUTH_KEYS.user_keys = AUTH_KEYS.user_keys + [uk]
        _persist_keys()
    from common.notify import notify
    notify("key_add", "API key added",
           f"Key created for user '{user or '(unnamed)'}'.", tags=["key"])
    return uk


# Per-key abuse-limit fields (common/key_limits.py resolves effective values).
_LIMIT_FIELDS = (
    "max_tokens", "max_prompt_tokens", "token_budget_per_min",
    "token_budget_per_hour", "rate_per_sec", "rate_per_min", "rate_per_hour",
)


def set_user_key_limits(key: str, limits: dict) -> bool:
    """Set per-key abuse limits (None clears a field -> config default applies).
    Never touches the key's ip/identity/permissions. Persists; hot-effective."""
    if AUTH_KEYS is None:
        return False
    updates = {}
    for f in _LIMIT_FIELDS:
        if f in limits:
            v = limits[f]
            if v is None:
                updates[f] = None
            else:
                v = int(v)
                if v < 0:
                    raise ValueError(f"{f} must be >= 0 (0 = unlimited)")
                updates[f] = v
    if not updates:
        return False
    with _key_lock:
        found = False
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                uk = uk.model_copy(update=updates)
                found = True
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    return True


def set_user_key_sync_quota(key: str, quota_mb: Optional[int]) -> bool:
    """Set a key's encrypted-sync storage quota in MB (None clears -> config
    web.sync_default_quota_mb applies; 0 = unlimited). Never touches the key's
    ip/identity/permissions. Persists; hot-effective. Returns False if not found."""
    if AUTH_KEYS is None:
        return False
    if quota_mb is not None:
        quota_mb = int(quota_mb)
        if quota_mb < 0:
            raise ValueError("sync_quota_mb must be >= 0 (0 = unlimited)")
    with _key_lock:
        found = False
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                uk = uk.model_copy(update={"sync_quota_mb": quota_mb})
                found = True
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    return True


def remove_user_key(key: str) -> bool:
    """Remove a user key by its token. Returns False if not found. Persists."""
    if AUTH_KEYS is None:
        return False
    with _key_lock:
        removed_user = next((uk.user for uk in AUTH_KEYS.user_keys if uk.key == key), None)
        remaining = [uk for uk in AUTH_KEYS.user_keys if uk.key != key]
        if len(remaining) == len(AUTH_KEYS.user_keys):
            return False
        AUTH_KEYS.user_keys = remaining
        _persist_keys()
    from common.notify import notify
    notify("key_remove", "API key removed",
           f"Key removed for user '{removed_user or '(unnamed)'}'.", tags=["key"])
    return True


def set_user_key_banned(key: str, banned: bool) -> bool:
    """Ban/unban a user key. Returns False if not found. Persists. A banned key
    is rejected at auth on the next request (no restart)."""
    if AUTH_KEYS is None:
        return False
    with _key_lock:
        found = False
        banned_user = None
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                uk = uk.model_copy(update={"banned": banned})
                found = True
                banned_user = uk.user
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    from common.notify import notify
    notify("key_ban", "API key banned" if banned else "API key unbanned",
           f"User '{banned_user or '(unnamed)'}' {'banned' if banned else 'unbanned'}.",
           tags=["key", "no_entry" if banned else "white_check_mark"])
    return True


def set_user_key_embeddings(key: str, allowed: bool) -> bool:
    """Grant/revoke embedding-model access for a user key. Returns False if not
    found. Persists; effective on the next request (no restart)."""
    if AUTH_KEYS is None:
        return False
    with _key_lock:
        found = False
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                uk = uk.model_copy(update={"allow_embeddings": allowed})
                found = True
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    return True


def embeddings_allowed_for_key(test_key: Optional[str]) -> bool:
    """Whether a key may use /v1/embeddings. Auth disabled -> everyone; the
    legacy api_key/admin_key always may; user keys need allow_embeddings."""
    if DISABLE_AUTH or AUTH_KEYS is None:
        return True
    if test_key is None:
        return False
    if test_key in (AUTH_KEYS.api_key, AUTH_KEYS.admin_key):
        return True
    for uk in AUTH_KEYS.user_keys:
        if uk.key == test_key:
            return uk.allow_embeddings and not uk.banned
    return False


async def check_embeddings_permission():
    """FastAPI dependency gating /v1/embeddings per API key. Runs AFTER
    check_api_key (which records the request's key in current_api_key)."""
    if DISABLE_AUTH:
        return
    if not embeddings_allowed_for_key(current_api_key.get()):
        raise HTTPException(
            403,
            "This API key is not allowed to use the embedding model. "
            "An admin can grant access via POST /v1/auth/keys/embeddings.",
        )


def set_user_key_rerank(key: str, allowed: bool) -> bool:
    """Grant/revoke rerank-model access for a user key. Returns False if not
    found. Persists; effective on the next request (no restart)."""
    if AUTH_KEYS is None:
        return False
    with _key_lock:
        found = False
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                uk = uk.model_copy(update={"allow_rerank": allowed})
                found = True
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    return True


def rerank_allowed_for_key(test_key: Optional[str]) -> bool:
    """Whether a key may use /rerank + /v1/rerank. Auth disabled -> everyone;
    the legacy api_key/admin_key always may; user keys need allow_rerank."""
    if DISABLE_AUTH or AUTH_KEYS is None:
        return True
    if test_key is None:
        return False
    if test_key in (AUTH_KEYS.api_key, AUTH_KEYS.admin_key):
        return True
    for uk in AUTH_KEYS.user_keys:
        if uk.key == test_key:
            return uk.allow_rerank and not uk.banned
    return False


async def check_rerank_permission():
    """FastAPI dependency gating /rerank + /v1/rerank per API key. Runs AFTER
    check_api_key (which records the request's key in current_api_key)."""
    if DISABLE_AUTH:
        return
    if not rerank_allowed_for_key(current_api_key.get()):
        raise HTTPException(
            403,
            "This API key is not allowed to use the rerank model. "
            "An admin can grant access via POST /v1/auth/keys/rerank.",
        )


def set_user_key_vision(key: str, allowed: bool) -> bool:
    """Grant/revoke vision (image input) access for a user key. Returns False if
    not found. Persists; effective on the next request (no restart)."""
    if AUTH_KEYS is None:
        return False
    with _key_lock:
        found = False
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                uk = uk.model_copy(update={"allow_vision": allowed})
                found = True
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    return True


def vision_allowed_for_key(test_key: Optional[str]) -> bool:
    """Whether a key may send images on chat completions. Auth disabled -> everyone;
    the legacy api_key/admin_key always may; user keys need allow_vision."""
    if DISABLE_AUTH or AUTH_KEYS is None:
        return True
    if test_key is None:
        return False
    if test_key in (AUTH_KEYS.api_key, AUTH_KEYS.admin_key):
        return True
    for uk in AUTH_KEYS.user_keys:
        if uk.key == test_key:
            return uk.allow_vision and not uk.banned
    return False


def check_vision_permission_sync():
    """Synchronous gate for image input inside chat completions (the request's key
    is already recorded in current_api_key by check_api_key). Raises 403 when the
    key lacks allow_vision."""
    if DISABLE_AUTH:
        return
    if not vision_allowed_for_key(current_api_key.get()):
        raise HTTPException(
            403,
            "This API key is not allowed to use vision (image input). "
            "An admin can grant access via POST /v1/auth/keys/vision.",
        )


def set_user_key_tts(key: str, allowed: bool) -> bool:
    """Grant/revoke TTS-proxy access (/v1/audio/speech) for a user key. Returns
    False if not found. Persists; effective on the next request (no restart)."""
    if AUTH_KEYS is None:
        return False
    with _key_lock:
        found = False
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                uk = uk.model_copy(update={"allow_tts": allowed})
                found = True
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    return True


def tts_allowed_for_key(test_key: Optional[str]) -> bool:
    """Whether a key may use the TTS proxy. Auth disabled -> everyone; the
    legacy api_key/admin_key always may; user keys need allow_tts."""
    if DISABLE_AUTH or AUTH_KEYS is None:
        return True
    if test_key is None:
        return False
    if test_key in (AUTH_KEYS.api_key, AUTH_KEYS.admin_key):
        return True
    for uk in AUTH_KEYS.user_keys:
        if uk.key == test_key:
            return uk.allow_tts and not uk.banned
    return False


async def check_tts_permission():
    """FastAPI dependency gating the TTS proxy per API key. Runs AFTER
    check_api_key (which records the request's key in current_api_key)."""
    if DISABLE_AUTH:
        return
    if not tts_allowed_for_key(current_api_key.get()):
        raise HTTPException(
            403,
            "This API key is not allowed to use text-to-speech. "
            "An admin can grant access via POST /v1/auth/keys/tts.",
        )


def set_user_key_comfyui(key: str, allowed: bool) -> bool:
    """Grant/revoke ComfyUI-proxy access (/v1/comfyui/*) for a user key. Returns
    False if not found. Persists; effective on the next request (no restart)."""
    if AUTH_KEYS is None:
        return False
    with _key_lock:
        found = False
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                uk = uk.model_copy(update={"allow_comfyui": allowed})
                found = True
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    return True


def comfyui_allowed_for_key(test_key: Optional[str]) -> bool:
    """Whether a key may use the ComfyUI proxy. Auth disabled -> everyone; the
    legacy api_key/admin_key always may; user keys need allow_comfyui."""
    if DISABLE_AUTH or AUTH_KEYS is None:
        return True
    if test_key is None:
        return False
    if test_key in (AUTH_KEYS.api_key, AUTH_KEYS.admin_key):
        return True
    for uk in AUTH_KEYS.user_keys:
        if uk.key == test_key:
            return uk.allow_comfyui and not uk.banned
    return False


async def check_comfyui_permission():
    """FastAPI dependency gating the ComfyUI proxy per API key. Runs AFTER
    check_api_key (which records the request's key in current_api_key)."""
    if DISABLE_AUTH:
        return
    if not comfyui_allowed_for_key(current_api_key.get()):
        raise HTTPException(
            403,
            "This API key is not allowed to use ComfyUI. "
            "An admin can grant access via POST /v1/auth/keys/comfyui.",
        )


def set_user_key_mcp(key: str, allowed: bool, urls: Optional[List[str]] = None) -> bool:
    """Grant/revoke MCP-bridge access (/v1/web/mcp/*) for a user key. Returns
    False if not found. Persists; effective on the next request (no restart).

    ``urls`` (when not None) also sets the key's MCP URL narrowing list:
    [] clears the narrowing (inherit the global boundary only); a non-empty
    list intersects with config mcp.allowed_urls. None leaves the list as-is
    (backward compatible with {key, allowed}-only callers)."""
    if AUTH_KEYS is None:
        return False
    with _key_lock:
        found = False
        new_list = []
        for uk in AUTH_KEYS.user_keys:
            if uk.key == key:
                update = {"allow_mcp": allowed}
                if urls is not None:
                    update["mcp_allowed_urls"] = urls or None
                uk = uk.model_copy(update=update)
                found = True
            new_list.append(uk)
        if not found:
            return False
        AUTH_KEYS.user_keys = new_list
        _persist_keys()
    return True


def mcp_urls_for_key(test_key: Optional[str]) -> Optional[List[str]]:
    """The key's MCP URL narrowing list (None = inherit the global boundary
    only). Legacy api/admin keys, auth-disabled servers and unknown keys have
    no narrowing; the global allowlist still applies to everyone."""
    if DISABLE_AUTH or AUTH_KEYS is None or test_key is None:
        return None
    if test_key in (AUTH_KEYS.api_key, AUTH_KEYS.admin_key):
        return None
    for uk in AUTH_KEYS.user_keys:
        if uk.key == test_key:
            return uk.mcp_allowed_urls or None
    return None


def mcp_allowed_for_key(test_key: Optional[str]) -> bool:
    """Whether a key may use the MCP bridge. Auth disabled -> everyone; the
    legacy api_key/admin_key always may; user keys need allow_mcp."""
    if DISABLE_AUTH or AUTH_KEYS is None:
        return True
    if test_key is None:
        return False
    if test_key in (AUTH_KEYS.api_key, AUTH_KEYS.admin_key):
        return True
    for uk in AUTH_KEYS.user_keys:
        if uk.key == test_key:
            return uk.allow_mcp and not uk.banned
    return False


async def check_mcp_permission():
    """FastAPI dependency gating the MCP bridge per API key. Runs AFTER
    check_api_key (which records the request's key in current_api_key)."""
    if DISABLE_AUTH:
        return
    if not mcp_allowed_for_key(current_api_key.get()):
        raise HTTPException(
            403,
            "This API key is not allowed to use MCP servers. "
            "An admin can grant access via POST /v1/auth/keys/mcp.",
        )
