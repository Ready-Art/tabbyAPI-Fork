"""Per-API-key abuse limits (ReadyArt fork).

Each user key can carry individual limits (api_tokens.yml, hot-editable via
POST /v1/auth/keys/limits); unset fields fall back to the config `limits:`
defaults (0 = unlimited). The legacy api_key/admin_key are always exempt.

Enforced:
  * request rate      -- rate_per_sec / rate_per_min / rate_per_hour
                         (sliding windows, checked at endpoint admission)
  * prompt size       -- max_prompt_tokens (checked where the prompt is
                         tokenized, before generation starts)
  * generation length -- max_tokens (explicit larger requests rejected;
                         auto-filled lengths clamped)
  * input-token budget-- token_budget_per_min / token_budget_per_hour count
                         UNCACHED prompt tokens only (prompt_tokens minus
                         cached_tokens), charged at request completion when
                         the cache-hit count is known. In-flight jobs can
                         overshoot briefly; admission checks stop new ones.

Counters persist to key_limits.yml (60 s flush + shutdown) so a restart does
not reset budgets. 429 answers carry Retry-After.
"""

import collections
import os
import threading
import time
from typing import Optional

from fastapi import HTTPException
from ruamel.yaml import YAML

from common.logger import xlogger
from common.tabby_config import config

_STORE_FILE = "key_limits.yml"

_LIMIT_FIELDS = (
    "max_tokens",
    "max_prompt_tokens",
    "token_budget_per_min",
    "token_budget_per_hour",
    "rate_per_sec",
    "rate_per_min",
    "rate_per_hour",
)

_lock = threading.Lock()
# key_id -> {"req": deque[ts], "tok": deque[(ts, n)]}
_state: dict = {}
_dirty = False
_loaded = False

_REQ_WINDOW = 3600.0
_TOK_WINDOW = 3600.0


def _key_id(key: str) -> str:
    import hashlib

    return hashlib.sha256(key.encode("utf8")).hexdigest()[:32]


def _exempt(key: Optional[str]) -> bool:
    """Legacy owner keys and auth-disabled mode are never limited."""
    import common.auth as auth

    if auth.DISABLE_AUTH or auth.AUTH_KEYS is None or not key:
        return True
    return key in (auth.AUTH_KEYS.api_key, auth.AUTH_KEYS.admin_key)


def sync_quota_for_key(key: Optional[str]) -> int:
    """Effective encrypted-sync storage quota (MB) for a key: the per-key
    sync_quota_mb wins, else config web.sync_default_quota_mb (0 = unlimited).
    Applies to every key, including the legacy owner keys (sync is opt-in per
    user, not an abuse limit)."""
    import common.auth as auth

    default = int(getattr(config.web, "sync_default_quota_mb", 1024) or 0)
    if key and auth.AUTH_KEYS is not None:
        for u in auth.AUTH_KEYS.user_keys:
            if u.key == key:
                v = getattr(u, "sync_quota_mb", None)
                return max(0, int(v)) if v is not None else default
    return default


def limits_for_key(key: Optional[str]) -> dict:
    """Effective limits for a key: per-key value wins, else config default."""
    out = {f: 0 for f in _LIMIT_FIELDS}
    out["sync_quota_mb"] = sync_quota_for_key(key)
    if _exempt(key):
        return out
    import common.auth as auth

    uk = None
    for u in auth.AUTH_KEYS.user_keys:
        if u.key == key:
            uk = u
            break
    defaults = config.limits
    for f in _LIMIT_FIELDS:
        v = getattr(uk, f, None) if uk is not None else None
        if v is None:
            v = getattr(defaults, "default_" + f, 0) or 0
        out[f] = max(0, int(v))
    return out


def _bucket(key: str) -> dict:
    kid = _key_id(key)
    b = _state.get(kid)
    if b is None:
        b = {"req": collections.deque(), "tok": collections.deque()}
        _state[kid] = b
    return b


def _trim(b: dict, now: float):
    while b["req"] and now - b["req"][0] > _REQ_WINDOW:
        b["req"].popleft()
    while b["tok"] and now - b["tok"][0][0] > _TOK_WINDOW:
        b["tok"].popleft()


def check_request(key: Optional[str]):
    """Admission check: request rate windows + input-token budgets. Records the
    request on success. Raises 429 + Retry-When when a limit is exceeded."""
    if _exempt(key):
        return
    lim = limits_for_key(key)
    now = time.time()
    global _dirty
    with _lock:
        b = _bucket(key)
        _trim(b, now)

        def _rate_retry(window, limit):
            hits = [t for t in b["req"] if now - t < window]
            if limit > 0 and len(hits) >= limit:
                return max(1, int(window - (now - hits[0])) + 1)
            return 0

        def _tok_retry(window, limit):
            total = sum(n for t, n in b["tok"] if now - t < window)
            if limit > 0 and total >= limit:
                oldest = next(t for t, n in b["tok"] if now - t < window)
                return max(1, int(window - (now - oldest)) + 1)
            return 0

        retry = 0
        reason = ""
        for window, field, label in (
            (1.0, "rate_per_sec", "requests/second"),
            (60.0, "rate_per_min", "requests/minute"),
            (3600.0, "rate_per_hour", "requests/hour"),
        ):
            r = _rate_retry(window, lim[field])
            if r:
                retry, reason = max(retry, r), f"rate limit ({label})"
                break
        if not retry:
            for window, field, label in (
                (60.0, "token_budget_per_min", "input tokens/minute"),
                (3600.0, "token_budget_per_hour", "input tokens/hour"),
            ):
                r = _tok_retry(window, lim[field])
                if r:
                    retry, reason = max(retry, r), f"input-token budget ({label})"
                    break
        if retry:
            raise HTTPException(
                429,
                f"API key {reason} exceeded. Cached tokens are free; retry later.",
                headers={"Retry-After": str(retry)},
            )
        b["req"].append(now)
        _dirty = True


def charge_tokens(key: Optional[str], new_prompt_tokens: int):
    """Charge UNCACHED input tokens at completion (cached tokens don't count)."""
    if _exempt(key) or new_prompt_tokens <= 0:
        return
    global _dirty
    now = time.time()
    with _lock:
        b = _bucket(key)
        b["tok"].append((now, int(new_prompt_tokens)))
        _trim(b, now)
        _dirty = True


def check_prompt_size(context_len: int):
    """Per-key prompt-context cap. Call where the prompt token count is known.
    Raises KeyLimitExceededError (mapped to an OpenAI-style 400 by the endpoint
    handlers, including mid-stream)."""
    from common.auth import current_api_key
    from common.errors import KeyLimitExceededError

    key = current_api_key.get()
    if _exempt(key):
        return
    cap = limits_for_key(key)["max_prompt_tokens"]
    if cap > 0 and context_len > cap:
        raise KeyLimitExceededError(
            f"Prompt length {context_len} exceeds this API key's limit of "
            f"{cap} tokens. Shorten the conversation or ask an admin to raise the limit."
        )


def apply_max_tokens_cap(max_tokens: int, explicit: Optional[int]) -> int:
    """Per-key generation-length cap: explicit requests above the cap are
    rejected; auto-filled lengths are clamped to it."""
    from common.auth import current_api_key
    from common.errors import KeyLimitExceededError

    key = current_api_key.get()
    if _exempt(key):
        return max_tokens
    cap = limits_for_key(key)["max_tokens"]
    if cap <= 0:
        return max_tokens
    if explicit is not None and explicit > cap:
        raise KeyLimitExceededError(
            f"max_tokens {explicit} exceeds this API key's limit of {cap} tokens."
        )
    return min(max_tokens, cap)


async def check_key_rate_limit():
    """FastAPI dependency for generation endpoints. Runs AFTER check_api_key
    (which records the request's key in current_api_key)."""
    from common.auth import current_api_key

    check_request(current_api_key.get())


def usage_snapshot(key: str) -> dict:
    """Current window usage for the admin view."""
    now = time.time()
    with _lock:
        b = _state.get(_key_id(key))
        if b is None:
            return {"req_min": 0, "req_hour": 0, "tok_min": 0, "tok_hour": 0}
        _trim(b, now)
        return {
            "req_min": sum(1 for t in b["req"] if now - t < 60),
            "req_hour": len(b["req"]),
            "tok_min": sum(n for t, n in b["tok"] if now - t < 60),
            "tok_hour": sum(n for t, n in b["tok"]),
        }


# ---------------------------------------------------------------- persistence


def load():
    global _loaded
    if _loaded:
        return
    try:
        yaml = YAML(typ=["rt", "safe"])
        with open(_STORE_FILE, "r", encoding="utf8") as f:
            data = yaml.load(f) or {}
        now = time.time()
        with _lock:
            for kid, rec in (data.get("usage") or {}).items():
                b = {"req": collections.deque(), "tok": collections.deque()}
                for t in rec.get("req") or []:
                    if now - float(t) <= _REQ_WINDOW:
                        b["req"].append(float(t))
                for pair in rec.get("tok") or []:
                    if now - float(pair[0]) <= _TOK_WINDOW:
                        b["tok"].append((float(pair[0]), int(pair[1])))
                _state[str(kid)] = b
    except FileNotFoundError:
        pass
    except Exception as e:
        xlogger.warning(f"[key-limits] load failed ({type(e).__name__}: {e}); starting fresh")
    _loaded = True


def flush(force: bool = False):
    global _dirty
    with _lock:
        if not _dirty and not force:
            return
        now = time.time()
        data = {}
        for kid, b in _state.items():
            _trim(b, now)
            if b["req"] or b["tok"]:
                data[kid] = {
                    "req": list(b["req"]),
                    "tok": [list(p) for p in b["tok"]],
                }
        _dirty = False
    try:
        yaml = YAML(typ=["rt", "safe"])
        tmp = _STORE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf8") as f:
            yaml.dump({"usage": data}, f)
        os.replace(tmp, _STORE_FILE)
    except Exception as e:
        xlogger.warning(f"[key-limits] flush failed ({type(e).__name__}: {e})")
        with _lock:
            _dirty = True


def reset_for_tests():
    global _loaded, _dirty
    with _lock:
        _state.clear()
        _dirty = False
    _loaded = True
