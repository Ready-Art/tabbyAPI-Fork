"""Timestamped per-API-key usage tracking + unused-key auto-removal.

Every authenticated request records a use against the key's sha256 id (the raw
key is NEVER written here -- api_tokens.yml already holds the secrets). The
store flushes to key_usage.yml periodically and at shutdown. An hourly sweeper
removes user keys unused for web.unused_key_days (default 14, 0 = off); the
legacy api_key/admin_key are never auto-removed. Keys with no recorded usage
get a full grace period from the first sweep (first_seen baseline).
"""

import hashlib
import os
import threading
import time
from typing import Dict, List, Optional

from ruamel.yaml import YAML

from common.logger import xlogger

_USAGE_FILE = "key_usage.yml"

_lock = threading.Lock()
# key_id (sha256 prefix) -> {"first": unix, "last": unix, "count": int,
#                            "ips": {ip: {"first": unix, "last": unix, "count": int}}}
_usage: Dict[str, dict] = {}
_dirty = False
_loaded = False

# Keep only the most-recently-seen distinct IPs per key (admin history view).
_MAX_IPS = 100


def key_id(key: str) -> str:
    return hashlib.sha256(key.encode("utf8")).hexdigest()[:32]


def record(key: Optional[str], ip: Optional[str] = None):
    """Record one authenticated use of a key (and the client IP, when known).
    Cheap; called from the auth path. IP history is timestamped per distinct IP
    and capped to the _MAX_IPS most recently seen."""
    global _dirty
    if not key:
        return
    kid = key_id(key)
    now = time.time()
    with _lock:
        rec = _usage.get(kid)
        if rec is None:
            rec = {"first": now, "last": now, "count": 0, "ips": {}}
            _usage[kid] = rec
        rec["last"] = now
        rec["count"] += 1
        if ip and ip != "unknown":
            ips = rec.setdefault("ips", {})
            entry = ips.get(ip)
            if entry is None:
                ips[ip] = {"first": now, "last": now, "count": 1}
            else:
                entry["last"] = now
                entry["count"] += 1
            if len(ips) > _MAX_IPS:
                oldest = sorted(ips, key=lambda x: ips[x]["last"])[:len(ips) - _MAX_IPS]
                for old in oldest:
                    del ips[old]
        _dirty = True


def ips_for_key(key: str) -> List[dict]:
    """Admin view: distinct IPs seen for a key, most-recent first, each with
    first/last-seen timestamps and a use count. Never includes the raw key."""
    with _lock:
        rec = _usage.get(key_id(key))
        ips = (rec or {}).get("ips") or {}
        rows = [
            {"ip": ip, "first": e.get("first"), "last": e.get("last"), "count": e.get("count", 0)}
            for ip, e in ips.items()
        ]
    rows.sort(key=lambda r: r.get("last") or 0, reverse=True)
    return rows


def load():
    """Load the persisted usage store (startup). Missing file = fresh store."""
    global _loaded
    try:
        yaml = YAML(typ=["rt", "safe"])
        with open(_USAGE_FILE, "r", encoding="utf8") as f:
            data = yaml.load(f) or {}
        with _lock:
            for kid, rec in (data.get("usage") or {}).items():
                if isinstance(rec, dict) and "last" in rec:
                    ips = {}
                    for ip, e in (rec.get("ips") or {}).items():
                        if isinstance(e, dict) and "last" in e:
                            ips[str(ip)] = {
                                "first": float(e.get("first", e["last"])),
                                "last": float(e["last"]),
                                "count": int(e.get("count", 0)),
                            }
                    _usage[str(kid)] = {
                        "first": float(rec.get("first", rec["last"])),
                        "last": float(rec["last"]),
                        "count": int(rec.get("count", 0)),
                        "ips": ips,
                    }
    except FileNotFoundError:
        pass
    except Exception as e:
        xlogger.warning(f"[key-usage] load failed ({type(e).__name__}: {e}); starting fresh")
    _loaded = True


def flush(force: bool = False):
    """Persist the usage store atomically. No-op when nothing changed."""
    global _dirty
    with _lock:
        if not _dirty and not force:
            return
        data = {"usage": {kid: dict(rec) for kid, rec in _usage.items()}}
        _dirty = False
    try:
        yaml = YAML(typ=["rt", "safe"])
        tmp = _USAGE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf8") as f:
            yaml.dump(data, f)
        os.replace(tmp, _USAGE_FILE)
    except Exception as e:
        xlogger.warning(f"[key-usage] flush failed ({type(e).__name__}: {e})")
        with _lock:
            _dirty = True


def baseline_keys(keys: List[str]):
    """Give keys with no usage record a first_seen baseline of NOW so they get a
    full grace period before expiry (called at startup and before each sweep)."""
    now = time.time()
    with _lock:
        for key in keys:
            kid = key_id(key)
            if kid not in _usage:
                _usage[kid] = {"first": now, "last": now, "count": 0}


def usage_for_key(key: str) -> Optional[dict]:
    with _lock:
        rec = _usage.get(key_id(key))
        return dict(rec) if rec else None


def active_key_ids(window_s: float) -> Dict[str, float]:
    """key_id -> last-use timestamp for keys active within the window.
    Used by the community model-switch vote (common/model_vote.py)."""
    cutoff = time.time() - max(0.0, window_s)
    with _lock:
        return {kid: rec["last"] for kid, rec in _usage.items() if rec["last"] >= cutoff}


def sweep_expired(days: int) -> List[str]:
    """Remove user keys unused for `days` days. Returns the removed identifiers.
    Only touches user_keys -- never the legacy api_key/admin_key."""
    global _dirty
    if days <= 0:
        return []
    import common.auth as auth

    if auth.DISABLE_AUTH or auth.AUTH_KEYS is None:
        return []
    keys = auth.list_user_keys()
    baseline_keys([uk.key for uk in keys])
    cutoff = time.time() - days * 86400
    removed = []
    for uk in keys:
        rec = usage_for_key(uk.key)
        last = rec["last"] if rec else time.time()
        if last < cutoff:
            if auth.remove_user_key(uk.key):
                removed.append(uk.user or "(unnamed)")
                with _lock:
                    _usage.pop(key_id(uk.key), None)
                _dirty = True
    if removed:
        flush()
        xlogger.info(
            f"[key-usage] removed {len(removed)} unused key(s) (>{days} days idle): "
            + ", ".join(removed)
        )
    return removed


async def start_key_usage_tasks():
    """Background flusher (60 s) + hourly expiry sweeper. Returns the tasks so
    the caller can cancel them at shutdown."""
    import asyncio
    from common.tabby_config import config

    load()
    import common.auth as auth

    if auth.AUTH_KEYS is not None:
        baseline_keys([uk.key for uk in auth.AUTH_KEYS.user_keys])

    async def _flusher():
        while True:
            await asyncio.sleep(60)
            flush()
            try:
                from common import key_limits

                key_limits.flush()
            except Exception:
                pass

    async def _sweeper():
        while True:
            await asyncio.sleep(3600)
            try:
                days = int(config.web.unused_key_days or 0)
                sweep_expired(days)
            except Exception as e:
                xlogger.warning(f"[key-usage] sweep failed ({type(e).__name__}: {e})")
            try:
                from common import key_registration

                key_registration.prune()
            except Exception:
                pass

    return [asyncio.create_task(_flusher()), asyncio.create_task(_sweeper())]
