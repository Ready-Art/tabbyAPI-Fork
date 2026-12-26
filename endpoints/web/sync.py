"""Optional end-to-end-encrypted chat sync (/v1/web/sync/*).

The browser derives an AES-256-GCM key from a user passphrase (PBKDF2) and
encrypts every record + the manifest client-side. This server stores ONLY
opaque ciphertext and a public per-key salt — never the passphrase, the key,
or any plaintext. It cannot read content or structure: record filenames are
sha256(store:id) tokens and the manifest is encrypted too.

Storage layout (config web.sync_dir, default sync_store/):
    <sync_dir>/<keyhash>/salt          public salt (base64 text, set once)
    <sync_dir>/<keyhash>/manifest.enc  encrypted manifest (base64 text)
    <sync_dir>/<keyhash>/manifest.ver  plaintext version counter (concurrency)
    <sync_dir>/<keyhash>/rec/<token>   opaque record blob (raw ciphertext bytes)

keyhash = sha256(api key)[:32] (the raw key is never stored). Per-key storage
quota (web.sync_default_quota_mb, default 1 GB; per-key override via
/v1/auth/keys/sync-quota) is enforced on record PUTs (507 when exceeded).
Manifest PUTs carry the expected version -> 409 on conflict (optimistic
concurrency; the client re-pulls and retries). Every route requires a valid
API key. Requires web.enable + web.sync_enable.
"""

import asyncio
import hashlib
import pathlib
import re
from typing import Optional

import aiofiles
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

import common.auth as auth
from common.auth import check_api_key
from common.key_limits import sync_quota_for_key
from common.tabby_config import config

router = APIRouter()

_DEPS = [Depends(check_api_key)]

_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")
_MAX_REC_BYTES = 64 * 1024 * 1024          # 64 MB raw ciphertext per record
_MAX_MANIFEST_B64 = 8 * 1024 * 1024        # 8 MB base64 manifest
_SALT_BYTES = 16

# Per-key write locks (manifest version check-and-set + quota check-and-write).
_locks: dict = {}
_locks_guard = asyncio.Lock()


def _sync_enabled():
    if not config.web.enable or not getattr(config.web, "sync_enable", True):
        raise HTTPException(404, "Encrypted sync is disabled on this server.")


def _keyhash() -> str:
    key = auth.current_api_key.get()
    return hashlib.sha256((key or "__noauth__").encode("utf8")).hexdigest()[:32]


def _root() -> pathlib.Path:
    base = pathlib.Path(getattr(config.web, "sync_dir", "sync_store") or "sync_store")
    return base / _keyhash()


def _valid_token(token: str):
    if not _TOKEN_RE.match(token):
        raise HTTPException(400, "Invalid record token.")


async def _lock_for(kh: str) -> asyncio.Lock:
    async with _locks_guard:
        lk = _locks.get(kh)
        if lk is None:
            lk = asyncio.Lock()
            _locks[kh] = lk
        return lk


async def _read_bytes(path: pathlib.Path) -> Optional[bytes]:
    try:
        async with aiofiles.open(path, "rb") as f:
            return await f.read()
    except FileNotFoundError:
        return None


async def _atomic_write(path: pathlib.Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    async with aiofiles.open(tmp, "wb") as f:
        await f.write(data)
    # os.replace is atomic on POSIX; run off the event loop.
    await asyncio.to_thread(pathlib.Path.replace, tmp, path)


def _rec_dir(root: pathlib.Path) -> pathlib.Path:
    return root / "rec"


async def _rec_total(root: pathlib.Path) -> int:
    rd = _rec_dir(root)
    if not rd.is_dir():
        return 0
    return await asyncio.to_thread(lambda: sum(p.stat().st_size for p in rd.iterdir() if p.is_file()))


class SaltPut(BaseModel):
    salt: str = Field(..., min_length=16, max_length=64)


class ManifestPut(BaseModel):
    data: str = Field(..., min_length=1, max_length=_MAX_MANIFEST_B64)
    version: int = Field(..., ge=0)


class KeyringPut(BaseModel):
    # Encrypted keyring blob (base64): public ML-KEM key + hybrid DEK wraps,
    # encrypted client-side under the Argon2id passphrase KEK. Opaque to server.
    keyring: str = Field(..., min_length=1, max_length=65536)


# ---------------------------------------------------------------- salt


@router.get("/v1/web/sync/salt", dependencies=_DEPS)
async def sync_get_salt():
    """Public per-key salt (base64). null when this key has no sync data yet."""
    _sync_enabled()
    raw = await _read_bytes(_root() / "salt")
    return {"salt": raw.decode("utf8") if raw else None}


@router.put("/v1/web/sync/salt", dependencies=_DEPS)
async def sync_put_salt(data: SaltPut):
    """Set the public salt ONCE (first device). 409 if already set — the salt
    must stay stable so every device derives the same key from the passphrase."""
    _sync_enabled()
    import base64

    try:
        raw = base64.b64decode(data.salt, validate=True)
    except Exception:
        raise HTTPException(400, "salt must be base64.")
    if len(raw) != _SALT_BYTES:
        raise HTTPException(400, f"salt must decode to {_SALT_BYTES} bytes.")
    root = _root()
    lk = await _lock_for(_keyhash())
    async with lk:
        if (root / "salt").exists():
            raise HTTPException(409, "Salt already set for this key.")
        await _atomic_write(root / "salt", data.salt.encode("utf8"))
    return {"ok": True}


# ---------------------------------------------------------------- keyring


@router.get("/v1/web/sync/keyring", dependencies=_DEPS)
async def sync_get_keyring():
    """Encrypted per-key keyring (base64). null when this key has none yet. The
    blob is ciphertext (public ML-KEM key + hybrid DEK wraps encrypted under the
    passphrase KEK); the server cannot read it."""
    _sync_enabled()
    raw = await _read_bytes(_root() / "keyring.enc")
    return {"keyring": raw.decode("utf8") if raw else None}


@router.put("/v1/web/sync/keyring", dependencies=_DEPS)
async def sync_put_keyring(data: KeyringPut):
    """Set the encrypted keyring ONCE (first device). 409 if already set — it
    binds the passphrase + ML-KEM keypair to the data key and must stay stable."""
    _sync_enabled()
    root = _root()
    lk = await _lock_for(_keyhash())
    async with lk:
        if (root / "keyring.enc").exists():
            raise HTTPException(409, "Keyring already set for this key.")
        await _atomic_write(root / "keyring.enc", data.keyring.encode("utf8"))
    return {"ok": True}


# ---------------------------------------------------------------- manifest


async def _manifest_version(root: pathlib.Path) -> int:
    raw = await _read_bytes(root / "manifest.ver")
    try:
        return int(raw.decode("utf8")) if raw else 0
    except ValueError:
        return 0


@router.get("/v1/web/sync/manifest", dependencies=_DEPS)
async def sync_get_manifest():
    """Encrypted manifest (base64) + its version. 404 when none exists yet."""
    _sync_enabled()
    root = _root()
    data = await _read_bytes(root / "manifest.enc")
    if data is None:
        raise HTTPException(404, "No sync manifest for this key.")
    return {"data": data.decode("utf8"), "version": await _manifest_version(root)}


@router.put("/v1/web/sync/manifest", dependencies=_DEPS)
async def sync_put_manifest(data: ManifestPut):
    """Store the encrypted manifest. ``version`` is the version the client
    edited from; a mismatch means another device wrote first -> 409 with the
    current version so the client re-pulls and retries."""
    _sync_enabled()
    root = _root()
    lk = await _lock_for(_keyhash())
    async with lk:
        cur = await _manifest_version(root)
        if data.version != cur:
            raise HTTPException(409, detail=f"Manifest version conflict (current {cur}).")
        await _atomic_write(root / "manifest.enc", data.data.encode("utf8"))
        new = cur + 1
        await _atomic_write(root / "manifest.ver", str(new).encode("utf8"))
    return {"version": new}


# ---------------------------------------------------------------- records


@router.get("/v1/web/sync/rec/{token}", dependencies=_DEPS)
async def sync_get_rec(token: str):
    _sync_enabled()
    _valid_token(token)
    raw = await _read_bytes(_rec_dir(_root()) / token)
    if raw is None:
        raise HTTPException(404, "No such record.")
    return Response(content=raw, media_type="application/octet-stream")


@router.put("/v1/web/sync/rec/{token}", dependencies=_DEPS)
async def sync_put_rec(token: str, request: Request):
    """Store one opaque record blob (raw ciphertext bytes). Enforces the
    per-key storage quota (507 when the new total would exceed it)."""
    _sync_enabled()
    _valid_token(token)
    body = await request.body()
    if len(body) > _MAX_REC_BYTES:
        raise HTTPException(413, "Record too large.")
    root = _root()
    quota_mb = sync_quota_for_key(auth.current_api_key.get())
    lk = await _lock_for(_keyhash())
    async with lk:
        target = _rec_dir(root) / token
        old = target.stat().st_size if target.exists() else 0
        total = await _rec_total(root)
        new_total = total - old + len(body)
        if quota_mb > 0 and new_total > quota_mb * 1024 * 1024:
            raise HTTPException(
                507,
                f"Sync storage quota exceeded ({quota_mb} MB). "
                "Free space or ask an admin to raise this key's quota.",
            )
        await _atomic_write(target, body)
    return {"ok": True, "bytes": len(body)}


@router.delete("/v1/web/sync/rec/{token}", dependencies=_DEPS)
async def sync_delete_rec(token: str):
    _sync_enabled()
    _valid_token(token)
    root = _root()
    lk = await _lock_for(_keyhash())
    async with lk:
        target = _rec_dir(root) / token
        if target.exists():
            await asyncio.to_thread(target.unlink)
    return {"ok": True}


# ---------------------------------------------------------------- status


@router.get("/v1/web/sync/status", dependencies=_DEPS)
async def sync_status():
    """Storage summary for the calling key (no decryption): record count,
    total bytes, effective quota. ``exists`` = any sync data present."""
    _sync_enabled()
    root = _root()
    rd = _rec_dir(root)
    records = await asyncio.to_thread(lambda: len([p for p in rd.iterdir() if p.is_file()]) if rd.is_dir() else 0)
    total = await _rec_total(root)
    return {
        "exists": (root / "manifest.enc").exists() or records > 0,
        "records": records,
        "bytes": total,
        "quota_mb": sync_quota_for_key(auth.current_api_key.get()),
    }


# ---------------------------------------------------------------- admin clear/reset


def clear_key_sync(key: str, include_salt: bool = False) -> dict:
    """Admin maintenance: delete a key's encrypted sync storage.

    include_salt=False ("clear data"): remove records + manifest but KEEP the
    salt + keyring, so the user keeps their passphrase and re-syncs (same DEK)
    into an empty store.
    include_salt=True ("reset"): also remove the salt AND keyring — a
    forgotten-passphrase reset; the next sync login sets a NEW passphrase (new
    salt + keyring + DEK, empty store).

    Operates on the TARGET key's sha256 directory (not the caller's). Sync
    helper; the admin endpoint runs it off the event loop. Idempotent.
    """
    import shutil

    kh = hashlib.sha256((key or "__noauth__").encode("utf8")).hexdigest()[:32]
    base = pathlib.Path(getattr(config.web, "sync_dir", "sync_store") or "sync_store") / kh
    removed = {"records": 0, "manifest": False, "salt": False, "keyring": False}
    if not base.exists():
        return removed
    rd = base / "rec"
    if rd.is_dir():
        removed["records"] = len([p for p in rd.iterdir() if p.is_file()])
        shutil.rmtree(rd, ignore_errors=True)
    for name in ("manifest.enc", "manifest.ver"):
        p = base / name
        if p.exists():
            p.unlink()
            removed["manifest"] = True
    if include_salt:
        p = base / "salt"
        if p.exists():
            p.unlink()
            removed["salt"] = True
        kr = base / "keyring.enc"
        if kr.exists():
            kr.unlink()
            removed["keyring"] = True
    try:
        if base.exists() and not any(base.iterdir()):
            base.rmdir()
    except OSError:
        pass
    return removed
